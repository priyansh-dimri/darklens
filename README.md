# DarkLens

DarkLens detects and counts text-based dark patterns in e-commerce and quick-commerce screenshots using Tesseract OCR, trained NLP classifiers across three model tiers, and a spatial line-merging counter.

## Pipeline Overview

```
Screenshot -> OCR (Tesseract, PSM 12) -> Per-Line Classifier -> Spatial Line Merging -> Integer Count + Annotated Image/JSON
```

Three model tiers are implemented and compared on curated text (`ec-darkpattern`), external web screenshots (`ContextDP`), and Indian mobile-web pages:
- **Tier A (Classical)**: TF-IDF (word 1-2 grams + char_wb 2-5 grams, digit-masked) + `ComplementNB` / `LogisticRegression` / calibrated `LinearSVC`
- **Tier B (CharCNN)**: Character-level 1D CNN (`Conv1d` kernels 3, 4, 5) trained from scratch with PyTorch
- **Tier C (Transformer)**: Fine-tuned `distilbert-base-uncased`

## Repository Structure

```
src/darklens/       Core library (OCR, data prep, augmentation, Tier A/B/C models, counting, metrics, plots, CLI, labelling UI server)
scripts/            Pipeline scripts (dataset download, splits, OCR caching, training/eval, Indian prep)
config/             Fixed split recipes, OCR rules, label schema, codebook, and training configs
labeling/           Offline single-page annotation UI (index.html)
tests/              Unit and leakage-check test suite
HOW_TO_TEST.md      Step-by-step usage guide for inference, evaluation, labelling, and retraining
```

## Setup

Requires Python 3.11+ and [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (`tesseract-ocr` on Ubuntu/Debian, `brew install tesseract` on macOS).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation --no-deps
```

## Quick Start

```bash
# Run detection on a single screenshot or folder
python -m darklens.detect path/to/screenshot.png --out out_dir

# Download datasets and build leakage-safe splits
python scripts/download_data.py
python scripts/make_splits.py

# Run unit tests
pytest -q
```

See [HOW_TO_TEST.md](HOW_TO_TEST.md) for full CLI options, evaluation commands, labelling UI usage, and retraining instructions.
