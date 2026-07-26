# AV2 Multimodal Trajectory Prediction

This project predicts a focal agent's next 6 s from 5 s of agent history and HD-map lane centrelines. Inputs are translated and rotated into the focal agent's frame, encoded with masked MLP pools for agents and polylines, fused by a three-layer Transformer, and decoded into six cumulative-offset trajectories with mode probabilities. The model has 365,910 trainable parameters. Training uses a detached winner-takes-all regression target plus mode classification; all data are fixed padded tensors backed by packed NumPy memmaps.

## Validation results

The selected checkpoint is epoch 37, the lowest validation minADE during the 40-epoch cosine run (`1.1886 m`). `minADE₁` is the fair comparison with the single-mode baselines. The gap from `minADE₁` to `minADE₆` measures the benefit of multimodal prediction.

Oracle mode selection gives **1.19 m**, while the model's actual argmax selection gives **3.17 m**: nearly 2 m of error is mode selection rather than trajectory generation.

### Full val (N=5,000)

| Method | minADE₁ | minADE₆ | minFDE₆ | MR₆ | brier-minFDE₆ |
|---|---:|---:|---:|---:|---:|
| Model | 3.1694 | 1.1886 | 2.5294 | 0.4468 | 3.1414 |
| Constant velocity | 5.0325 | 5.0325 | 12.7790 | 0.8680 | 12.7790 |
| Constant yaw-rate | 5.1757 | 5.1757 | 13.6039 | 0.9306 | 13.6039 |

### Hard turns (>30°) (N=1,427)

| Method | minADE₁ | minADE₆ | minFDE₆ | MR₆ | brier-minFDE₆ |
|---|---:|---:|---:|---:|---:|
| Model | 3.6435 | 1.4918 | 3.3934 | 0.5501 | 3.9733 |
| Constant velocity | 6.5550 | 6.5550 | 17.5481 | 0.9411 | 17.5481 |
| Constant yaw-rate | 5.7249 | 5.7249 | 15.7594 | 0.9411 | 15.7594 |

### Intersections (N=1,493)

| Method | minADE₁ | minADE₆ | minFDE₆ | MR₆ | brier-minFDE₆ |
|---|---:|---:|---:|---:|---:|
| Model | 3.3474 | 1.3749 | 2.9478 | 0.5057 | 3.5682 |
| Constant velocity | 5.8728 | 5.8728 | 14.4188 | 0.8727 | 14.4188 |
| Constant yaw-rate | 5.5429 | 5.5429 | 14.5347 | 0.9397 | 14.5347 |

`brier-minFDE₆` is `minFDE₆ + (1 - p_best)²`. Each baseline has one mode with probability one, so its Brier penalty is zero and this column correctly equals plain minFDE.

## Selected world-frame forecasts

Each GIF shows lane centrelines in grey, focal history in black, ground truth in green, and all six predicted modes with opacity equal to their probabilities.

| Left turn | Roundabout |
|---|---|
| ![Left turn](assets/left_turn.gif) | ![Roundabout](assets/roundabout.gif) |

| Lane change | Stationary / creeping |
|---|---|
| ![Lane change](assets/lane_change.gif) | ![Stationary](assets/stationary.gif) |

| Highest-minADE failure |
|---|
| ![Worst forecast](assets/worst.gif) |

## Scope and reproducibility

This run trains on 20,000 AV2 scenarios and evaluates on 5,000 validation scenarios. It was trained on a fanless M2 MacBook Air with 8 GB unified memory; the 40-epoch run took 26 minutes 30 seconds wall-clock. Published AV2 models commonly train on roughly 200,000 scenarios, so these figures are not leaderboard-comparable.

`MAX_AGENTS=32` is a deliberate memory cap. It is reached by 34.5% of scenarios; when it is reached, the retained focal agent plus neighbours are sorted by distance at t=49, so the dropped agents are the farthest ones within the 50 m selection radius.

## Debugging notes

The overfit gate originally used a constant learning rate and exposed an optimizer-noise floor rather than a model defect: `3e-4 → 0.108 m`, `3e-5 → 0.031 m`, `3e-6 → 0.0012 m`, while cosine decay reached `0.0007 m` on the one-sample diagnostic. The fix was to the test schedule: its default now mirrors training with cosine decay from `3e-4` to zero, while retaining the `0.1 m` threshold, classification term, and weight decay.

## Correctness gates

18 CPU tests (`pytest tests/`). Beyond shape and NaN checks, the suite pins down failures that are silent in the loss curve:

- **Mask integrity** — masked positions overwritten with garbage; output must be unchanged. Catches inverted `key_padding_mask` polarity, which trains without error while attending only to padding.
- **Map sensitivity** — perturbing unmasked map polylines must change the output. Every other test here passes just as happily if the model ignores the map entirely.
- **Permutation invariance** — over non-focal agents and over map polylines.
- **Detached WTA index** — no gradient may flow through mode selection. Without this the six modes collapse onto one trajectory.
- **Geometry round-trip** — `denormalize(normalize(x)) == x` on real scenarios.
- **Overfit gate** — 8 samples to minADE < 0.1 m.

## Reproducing

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Data (~6.5 GB for 20k train + 5k val)
brew install s5cmd
bash scripts/download.sh

python src/preprocess.py --split train --limit 20000 --out data/proc/train
python src/preprocess.py --split val   --limit 5000  --out data/proc/val

PYTORCH_ENABLE_MPS_FALLBACK=1 python -B src/train.py --device mps --name v1
```

`scripts/download.sh` selects the first 20,000 train and 5,000 validation scenario IDs in stable order from Argoverse's public S3 bucket. It needs no AWS account, but you should read and accept the AV2 data terms before downloading.

## Commands

```bash
# Evaluate the best validation checkpoint.
PYTORCH_ENABLE_MPS_FALLBACK=1 python -B src/eval.py \
  --device mps --checkpoint runs/v1/checkpoint_epoch_037.pt

# Regenerate all selected GIFs.
PYTORCH_ENABLE_MPS_FALLBACK=1 python -B src/viz.py \
  --device mps --checkpoint runs/v1/checkpoint_epoch_037.pt --select all
```
