# EPIC promoter prediction

We trained models for the [EPIC challenge](https://epic.autosome.org/) to predict where transcription starts on each DNA strand. This repository lets you run one of our trained CNNs for each challenge species. Each checkpoint was trained on the full official training split for its species and used as a member of a submitted ensemble.

## Run a model

1. Install Python 3.12 or 3.13 and run `python -m pip install -r requirements.txt`.
2. Download a species checkpoint and `weights.json` from [the release](https://github.com/not-a-feature/epic-promoter/releases/tag/v0.1.0) into a `weights` directory.
3. Extract the [official EPIC baseline archive](https://epic.autosome.org/assets/downloads/epic_solution.tar.gz). The predictor uses its `code/model.py` for the InitiationNet architecture.
4. Run the predictor on an uncompressed FASTA file.

```sh
python predict.py --fasta sequence.fa --species moth --weights-dir weights \
  --baseline-model epic_solution/code/model.py --output scores.tsv
```

The TSV has one row per base with a 0-based coordinate and two raw scores, one for each strand. The model uses 16,384 bp of context and returns the central 7,168 positions per tile. It averages predictions across offsets of −256, 0 and +256 bp. Use `--device cuda` for GPU inference. CPU works for short sequences.

| Weight file | Reference assembly |
|---|---|
| `bug-cnn.pt` | `Ofas_2.0` |
| `dogfish-cnn.pt` | `sSquSuc5.hap2` |
| `moth-cnn.pt` | `ilPloInte3.2` |
| `octopus-cnn.pt` | `ASM119413v2` |
| `oyster-cnn.pt` | `cgigas_uk_roslin_v1` |

## How the submissions were built

The full submissions combined base-resolution CNNs with models based on the functionally post-trained [Nucleotide Transformer v3](https://www.biorxiv.org/content/10.64898/2025.12.22.695963v1). We used pooled, repeat-filtered csRNA-seq counts and added matched small-RNA control prediction as a training objective for selected models. Species-specific ensembles combined initiation and abundance scores. A rank-to-score mapping controlled ties in the five-decimal submission format.

This release covers the five CNN checkpoints listed above. Its TSV contains single-model scores. Reproducing the full submissions also requires the other trained members, the ensemble recipe and the challenge export step. The fine-tuned NTv3 weights are excluded because we could not verify redistribution permission under the InstaDeep model license.

The official reference genome sequences, training tracks and masks are available from the [EPIC data release](https://doi.org/10.5281/zenodo.22285754).
