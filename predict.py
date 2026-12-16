"""Predict raw strand-specific initiation scores with an EPIC CNN checkpoint."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


BASELINE_SHA256 = "60ee31dcb5cea3e81a11e24198e5afd59ad5d3b7eb8b2f2deebfdc9d3de2129c"
TILE, HALO = 7168, 4608
SHIFTS = (-256, 0, 256)
SPECIES = ("bug", "dogfish", "moth", "octopus", "oyster")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def interpolate(x, size, mode, align_corners):
    if mode != "linear" or align_corners:
        raise ValueError("Expected linear interpolation without aligned corners")
    coordinate = (torch.arange(size, device=x.device, dtype=torch.float32) + 0.5)
    coordinate = (coordinate * (x.shape[-1] / size) - 0.5).clamp(0, x.shape[-1] - 1)
    left = coordinate.floor().long()
    right = (left + 1).clamp(max=x.shape[-1] - 1)
    return torch.lerp(x.index_select(-1, left), x.index_select(-1, right), coordinate - left)


def build_model(baseline):
    if digest(baseline) != BASELINE_SHA256:
        raise ValueError("Baseline model.py does not match the official version used in training")
    spec = importlib.util.spec_from_file_location("epic_baseline", baseline)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.F = SimpleNamespace(gelu=F.gelu, interpolate=interpolate)
    model = module.InitiationNet(ch_local=64, tower=(96, 128, 160, 192), stride=4)
    model.head[-1] = nn.Conv1d(64, 2, 1)
    return model


def load_model(baseline, weights, species, device):
    manifest = json.loads((weights / "weights.json").read_text(encoding="utf-8"))
    entry = manifest[species]
    checkpoint = weights / f"{species}-cnn.pt"
    if digest(checkpoint) != entry["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {species}")
    model = build_model(baseline)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict({key.removeprefix("plus_model."): value for key, value in state.items()})
    return model.eval().to(device)


def fasta(path):
    name = None
    seq = bytearray()
    with path.open("rb") as stream:
        for line in stream:
            line = line.strip()
            if line.startswith(b">"):
                if name is not None:
                    yield name, seq
                name = line[1:].split()[0].decode("utf-8")
                seq = bytearray()
            elif line:
                if name is None:
                    raise ValueError("FASTA sequence appeared before a header")
                seq.extend(line)
    if name is None:
        raise ValueError("No FASTA records")
    yield name, seq


@torch.inference_mode()
def tile_scores(model, sequence, device):
    channels = torch.zeros((256, 6), device=device)
    channels[:, 5] = 1
    for base, letter in enumerate(b"ACGT"):
        channels[letter, 5] = 0
        channels[letter, base] = 1
        channels[letter + 32, 5] = 0
        channels[letter + 32, base] = 1
        channels[letter + 32, 4] = 1
    reverse = [3, 2, 1, 0, 4, 5]
    length = TILE + 2 * HALO
    for start in range(0, len(sequence), TILE):
        size = min(TILE, len(sequence) - start)
        total = torch.zeros((2, size), device=device)
        for shift in SHIFTS:
            left = start - HALO + shift
            lo, hi = max(0, left), min(len(sequence), left + length)
            bases = bytearray(b"N" * length)
            bases[lo - left:hi - left] = sequence[lo:hi]
            x = channels[torch.frombuffer(bases, dtype=torch.uint8).to(device, dtype=torch.long)].T
            views = torch.stack((x, x[reverse].flip(-1)))
            both = model(views)[:, 0]
            aligned = torch.stack((both[0], both[1].flip(-1)))
            offset = HALO - shift
            total += aligned[:, offset:offset + size]
        yield start, (total / len(SHIFTS)).T.cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", required=True, choices=SPECIES)
    for name in ("fasta", "baseline-model", "weights-dir", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = load_model(args.baseline_model, args.weights_dir, args.species, args.device)
    with args.output.open("x", encoding="utf-8") as out:
        out.write("contig\tposition\tplus\tminus\n")
        for contig, seq in fasta(args.fasta):
            for start, scores in tile_scores(model, seq, args.device):
                out.writelines(f"{contig}\t{position}\t{plus:.8g}\t{minus:.8g}\n"
                               for position, (plus, minus) in enumerate(scores, start))


if __name__ == "__main__":
    main()
