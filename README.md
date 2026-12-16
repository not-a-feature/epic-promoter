# EPIC promoter prediction

We trained models for the [EPIC challenge](https://epic.autosome.org/) to predict where transcription starts on each DNA strand. This repository lets you run one of our trained CNNs for each challenge species. Each checkpoint was trained on the full official training split for its species and used as a member of a submitted ensemble.

If you already have a sequence you want to score, start with a released checkpoint. Use the training script to fit the same CNN architecture on EPIC's supplied reads or to experiment with the training settings.

## Run a model

1. Install Python 3.12 or 3.13 and run `python -m pip install -r requirements.txt`.
2. Download a species checkpoint and `weights.json` from [the latest release](https://github.com/not-a-feature/epic-promoter/releases/latest) into a `weights` directory.
3. Extract the [official EPIC baseline archive](https://epic.autosome.org/assets/downloads/epic_solution.tar.gz). The predictor uses its `code/model.py` for the InitiationNet architecture.
4. Run the predictor on an uncompressed FASTA file.

```sh
python predict.py --fasta sequence.fa --species moth --weights-dir weights \
  --baseline-model epic_solution/code/model.py --output scores.tsv
```

The output is a TSV with columns `contig`, `position`, `plus` and `minus`. Coordinates are zero-based and refer to the supplied FASTA, including for minus-strand predictions. The scores are raw model outputs. Higher scores indicate stronger predicted initiation. Use `--device cuda` for GPU inference. CPU works for short sequences.

| Species | Weight file | Reference assembly | Training updates |
|---|---|---|---:|
| Large milkweed bug | `bug-cnn.pt` | `Ofas_2.0` | 90,000 |
| Pacific spiny dogfish | `dogfish-cnn.pt` | `sSquSuc5.hap2` | 90,000 |
| Indianmeal moth | `moth-cnn.pt` | `ilPloInte3.2` | 144,000 |
| California two-spot octopus | `octopus-cnn.pt` | `ASM119413v2` | 90,000 |
| Pacific oyster | `oyster-cnn.pt` | `cgigas_uk_roslin_v1` | 90,000 |

Each checkpoint contains 2,525,122 trainable parameters plus batch normalization buffers. The release manifest records the SHA-256 of each file and its source training checkpoint. The predictor checks the downloaded weight file and the baseline architecture source before loading the model.

## What the CNN predicts

The CNN uses the organizers' InitiationNet architecture with two output heads. Its local convolutional branch preserves base resolution, while a strided convolutional tower captures broader context. The first head learns per-base initiation signal. The second learns whether any initiation was observed within a 65-bp neighborhood and serves as an auxiliary objective during training.

The input has four base channels, a lowercase flag for soft-masked sequence, and an unknown-base flag. The same network runs on the input sequence and its reverse complement. The reverse-complement output is flipped back to the original coordinates and reported as the minus strand. Each pass uses 16,384 bp of sequence context and retains the central 7,168 positions. The predictor aligns and averages raw scores from offsets of −256, 0 and +256 bp.

## Train a CNN

Download and unpack an assembly from the [EPIC data release](https://doi.org/10.5281/zenodo.22285754). For example, with `ilPloInte3.2` under `raw/` and the official baseline archive extracted to `epic_solution/`, prepare the encoded sequence and whitelist with the baseline's `prep_genome.py`.

```sh
python -c "import runpy; runpy.run_path('epic_solution/code/prep_genome.py')['prep']('raw', 'ilPloInte3.2', 'prepared/ilPloInte3.2')"
python train.py --species moth --no-holdout --steps 144000 \
  --prepared prepared/ilPloInte3.2 \
  --tracks raw/ilPloInte3.2/for_participants \
  --baseline-model epic_solution/code/model.py --output moth-trained
```

The script pools the two repeat-filtered csRNA-seq BEDs and trains on the official training whitelist. It uses the two-strand CNN, log-transformed count and nearby-initiation losses, and AdamW with warmup and cosine decay. The output directory contains a checkpoint and `weights.json` that work directly with `predict.py --weights-dir moth-trained`. For a quick check, use `--steps 1 --warmup 0 --batch-size 1 --device cpu`.

Training draws about half its windows around observed initiation sites and the rest uniformly from whitelisted bases. The primary loss is a Poisson objective applied to `log2(1 + count)`. The neighborhood head uses binary cross-entropy, weighted at 0.1. By default, Moth uses a peak learning rate of 0.002 and weight decay of 0.1. The other species use 0.001 and 0.01. The training log records loss and gradient norm.

The training script starts from scratch. Some released weights started from a previously trained Moth CNN, and historical runs used a separate training pipeline. The script reproduces the model family and core objective rather than the exact released checkpoints.

## How the submissions were built

The full submissions combined base-resolution CNNs with models based on the functionally post-trained [Nucleotide Transformer v3](https://www.biorxiv.org/content/10.64898/2025.12.22.695963v1). We used pooled, repeat-filtered csRNA-seq counts and added matched small-RNA control prediction as a training objective for selected models. Species-specific ensembles combined initiation and abundance scores. A rank-to-score mapping controlled ties in the five-decimal submission format.

This release covers the five CNN checkpoints listed above. Its TSV contains single-model scores. Reproducing the full submissions also requires the other trained members, the ensemble recipe and the challenge export step. The fine-tuned NTv3 weights are excluded because we could not verify redistribution permission under the InstaDeep model license.

The official reference genome sequences, training tracks and masks are available from the [EPIC data release](https://doi.org/10.5281/zenodo.22285754).

## EPIC performance

The figure shows average precision and dense-rank correlation for our highest-ranked submitted ensemble for each species on 16 December 2026. These are public evaluation scores for the full ensembles. The CNN checkpoints in this repository were components of those ensembles. [EPIC evaluation metrics](https://epic.autosome.org/docs/performance-evaluation-metrics)

![Average precision and dense-rank correlation for the submitted EPIC ensembles](figures/performance.png)

The [source table](figures/performance.csv) lists the exact scores and submission IDs. To regenerate the figure, install Matplotlib and run `python plot_performance.py`.
