"""Fit the release CNN on official EPIC training contigs."""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from predict import HALO, SPECIES, TILE, build_model, digest

ASSEMBLIES = dict(bug="Ofas_2.0", dogfish="sSquSuc5.hap2", moth="ilPloInte3.2",
                  octopus="ASM119413v2", oyster="cgigas_uk_roslin_v1")


class TrainingData:
    def __init__(self, prepared, tracks, seed):
        self.rng = np.random.default_rng(seed)
        metadata = json.loads((prepared / "contigs.json").read_text(encoding="utf-8"))
        self.sequence = np.memmap(prepared / "seq.u8", dtype=np.uint8, mode="r")
        self.contigs = metadata["contigs"]
        with np.load(prepared / "wl_train.npz", allow_pickle=False) as whitelist:
            names, starts, ends = (whitelist[k] for k in ("contig", "start", "end"))
        self.assembly = metadata["assembly"]
        ordered = np.lexsort((starts, names))
        names, starts, ends = names[ordered], starts[ordered], ends[ordered]
        unique, offsets = np.unique(names, return_index=True)
        self.names = unique.tolist()
        if not self.names or any("test" in self.contigs[c]["subsets"] for c in self.names):
            raise ValueError("Expected training contigs disjoint from the official test contigs")
        self.regions = {}
        self.rows = []
        boundaries = [*offsets, len(names)]
        for i, name in enumerate(self.names):
            part = slice(boundaries[i], boundaries[i + 1])
            lo, hi = starts[part], ends[part]
            if np.any(hi <= lo) or np.any(lo[1:] < hi[:-1]):
                raise ValueError(f"Invalid training intervals for {name}")
            self.regions[name] = (lo, hi)
            self.rows.extend((name, int(a), int(b)) for a, b in zip(lo, hi, strict=True))
        self.cumulative = np.cumsum([b - a for _, a, b in self.rows], dtype=np.int64)
        pooled = {name: {} for name in self.names}
        sources = sorted(tracks.glob("csRNA-*-train.bed.gz"))
        if len(sources) != 2:
            raise ValueError("Expected two repeat-filtered csRNA-seq training BED files")
        for source in sources:
            with gzip.open(source, "rt") as stream:
                for line in stream:
                    name, start, end, _, count, strand, *_ = line.split()
                    if name not in pooled:
                        continue
                    start, end, count = int(start), int(end), int(count)
                    if not (0 <= start < end <= self.contigs[name]["len"]
                            and count >= 0 and strand in ("+", "-")):
                        raise ValueError(f"Invalid row in {source}")
                    if count:
                        target = pooled[name]
                        for position in range(start, end):
                            key = 2 * position + (strand == "-")
                            target[key] = target.get(key, 0) + count
        self.targets = {}
        self.positives = []
        for name, counts in pooled.items():
            keys = np.asarray(sorted(counts), dtype=np.int64)
            pos = keys // 2
            lo, hi = self.regions[name]
            index = np.searchsorted(lo, pos, side="right") - 1
            if np.any((index < 0) | (pos >= hi[index])):
                raise ValueError(f"Training counts outside the whitelist for {name}")
            self.targets[name] = (keys, np.asarray([counts[k] for k in keys], dtype=np.float32))
            self.positives.extend((name, int(p)) for p in np.unique(pos))
        if not self.positives:
            raise ValueError("No positive training positions")

    def batch(self, size, device):
        examples = [self.positives[i] for i in
                    self.rng.integers(len(self.positives), size=(size + 1) // 2)]
        for index in self.rng.integers(self.cumulative[-1], size=size - len(examples)):
            row = int(np.searchsorted(self.cumulative, index, side="right"))
            name, a, b = self.rows[row]
            examples.append((name, int(b - (self.cumulative[row] - index))))
        codes = np.full((size, TILE + 2 * HALO), 8, dtype=np.uint8)
        target = np.zeros((size, 2, TILE), dtype=np.float32)
        mask = np.zeros((size, TILE), dtype=bool)
        for i, (name, center) in enumerate(examples):
            start = center - TILE // 2
            end = start + TILE
            left = start - HALO
            bounds = self.contigs[name]
            lo, hi = max(0, left), min(bounds["len"], end + HALO)
            offset = bounds["off"]
            codes[i, lo - left:hi - left] = self.sequence[offset + lo:offset + hi]
            starts, ends = self.regions[name]
            first = np.searchsorted(ends, start, side="right")
            last = np.searchsorted(starts, end, side="left")
            for a, b in zip(starts[first:last], ends[first:last], strict=True):
                mask[i, max(start, a) - start:min(end, b) - start] = True
            keys, counts = self.targets[name]
            a, b = np.searchsorted(keys, [2 * start, 2 * end])
            selected = keys[a:b]
            target[i, selected % 2, selected // 2 - start] = counts[a:b]
        return (torch.as_tensor(codes, dtype=torch.long, device=device),
                torch.as_tensor(target, device=device), torch.as_tensor(mask, device=device))


def objective(predictions, target, mask):
    rate = predictions[:, :, 0].float().clamp(-20, 15)
    transformed = torch.log2(1 + target)
    exact = ((rate.exp() - transformed * rate) * mask[:, None]).sum() / (2 * mask.sum())
    positive = ((target > 0) & mask[:, None]).float()
    nearby = F.max_pool1d(positive, 65, stride=1, padding=32)
    eligible = F.avg_pool1d(mask[:, None].float(), 65, stride=1, padding=32) == 1
    aux = F.binary_cross_entropy_with_logits(predictions[:, :, 1].float(), nearby, reduction="none")
    return exact + 0.1 * (aux * eligible).sum() / (2 * eligible.sum().clamp_min(1))


def train(args):
    if not 0 <= args.warmup < args.steps or args.batch_size < 1:
        raise ValueError("Expected positive batch size and 0 <= warmup < steps")
    data = TrainingData(args.prepared, args.tracks, args.seed)
    if data.assembly != ASSEMBLIES[args.species]:
        raise ValueError(f"{args.species} requires assembly {ASSEMBLIES[args.species]}")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    channels = torch.zeros((9, 6), device=device)
    for base in range(4):
        channels[base, base] = channels[base + 4, base] = channels[base + 4, 4] = 1
    channels[8, 5] = 1
    model = build_model(args.baseline_model).to(device)
    with torch.no_grad():
        model.head[-1].bias.copy_(torch.tensor([-8., 0.], device=device))
    learning_rate = args.learning_rate or (0.002 if args.species == "moth" else 0.001)
    weight_decay = args.weight_decay
    if weight_decay is None:
        weight_decay = 0.1 if args.species == "moth" else 0.01
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with (args.output / "training.jsonl").open("x", encoding="utf-8") as log:
        for step in range(args.steps):
            progress = max(0., (step - args.warmup) / max(1, args.steps - args.warmup - 1))
            scale = ((step + 1) / args.warmup if step < args.warmup else
                     0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
            optimizer.param_groups[0]["lr"] = learning_rate * scale
            codes, target, mask = data.batch(args.batch_size, device)
            x = channels[codes].transpose(1, 2)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                plus = model(x)
                minus = model(x[:, [3, 2, 1, 0, 4, 5]].flip(-1)).flip(-1)
            predictions = torch.stack((plus, minus), dim=1)[..., HALO:HALO + TILE]
            loss = objective(predictions, target, mask)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
                row = json.dumps(dict(step=step + 1, loss=loss.item(), gradient_norm=norm.item()))
                log.write(row + "\n")
                log.flush()
                print(row, flush=True)
    file = args.output / f"{args.species}-cnn.pt"
    torch.save({f"plus_model.{name}": tensor.cpu() for name, tensor in model.state_dict().items()}, file)
    manifest = {args.species: dict(assembly=data.assembly, file=file.name, sha256=digest(file),
                                  steps=args.steps, seed=args.seed, fit_all_training=True)}
    (args.output / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", required=True, choices=SPECIES)
    parser.add_argument("--no-holdout", required=True, action="store_true")
    for name in ("prepared", "tracks", "baseline-model", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--warmup", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
