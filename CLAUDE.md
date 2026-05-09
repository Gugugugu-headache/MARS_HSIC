# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MARS_HSIC — Mars Hyperspectral Image Classification with HybridSN (3D-CNN + 2D-CNN). Classifies mineral compositions in Martian surface hyperspectral images from the CRISM instrument.

## Data

Training data in `TrainingDataAndLables/` (typo in folder name preserved). Each region has a pair of `.mat` files:
- `*.mat` — hyperspectral cube (H × W × Bands), ~136–156 MB
- `*_train_gt.mat` — ground truth labels (0=unlabeled, 1..N=class)

Regions: CopratesChasma (5 classes, 372 bands), GaleCrater (8 classes, 393 bands), MelasChasma (5 classes, 422 bands). Labeled pixels are ~2.5% of total; classes are heavily imbalanced.

## Commands

```bash
uv sync                              # Install dependencies
uv run main.py --region CopratesChasma           # Train with defaults
uv run main.py --region GaleCrater --epochs 150  # Custom epochs
uv run main.py --help                 # All options
```

## Architecture

| File | Role |
|------|------|
| `dataset.py` | Load .mat, patch extraction (centered on labeled pixels), band normalization, minority oversampling, stratified train/test split |
| `model.py` | HybridSN: Conv3D(8→16→32) → reshape → Conv2D(64) → FC(256→128→num_classes) |
| `train.py` | Training loop, class-weighted CrossEntropy, evaluation (OA/AA/Kappa/F1), saves best model |
| `utils.py` | Plotting (loss curve, confusion matrix), metric computation |
| `main.py` | CLI entry point with argparse |

## Key Design Decisions

- Minority classes oversampled to 100 samples minimum
- Class weights computed as inverse frequency for CrossEntropy loss
- Patches are zero-padded at spatial boundaries
- Best model checkpoint saved by test OA
- Outputs: `{region}_best_model.pth`, `{region}_loss.png`, `{region}_confusion.png`

## Tech Stack

- Python 3.11, `uv` package manager
- PyTorch, scipy, numpy, scikit-learn, matplotlib, seaborn
