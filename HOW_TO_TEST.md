# How to Test DarkLens

This guide covers running DarkLens on individual screenshots or folders, re-running locked evaluations, labelling new Indian-app screenshots, retraining models, reading metrics, and troubleshooting.

---

## 1. Open a Terminal & Activate `.venv`

Install **Tesseract OCR** first so `tesseract` is on your system `PATH`:
- **Linux (Ubuntu/Debian)**: `sudo apt-get install tesseract-ocr`
- **macOS (Homebrew)**: `brew install tesseract`
- **Windows**: install Tesseract OCR (UB Mannheim installer) and add its install directory to `PATH`.

Open a terminal in the repository root, activate `.venv` (or call its Python binary directly), and verify the CLI:

```bash
# Linux / macOS
cd /path/to/btp
source .venv/bin/activate
.venv/bin/python -m darklens.detect --help
```

```powershell
# Windows (PowerShell)
cd C:\path\to\btp
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m darklens.detect --help
```

---

## 2. Test One Screenshot

Run the detector on a single screenshot (`--model best` defaults to the frozen headline pipeline in `config/frozen_pipeline.json`: Tier A `classical`, `ComplementNB(alpha=0.1)`, `t=0.999995`, `g=1.0`):

```bash
# Linux / macOS
.venv/bin/python -m darklens.detect path/to/screenshot.png --out results/demo_out
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m darklens.detect path\to\screenshot.png --out results\demo_out
```

Optional flags:
- `--model best|classical|charcnn|transformer`: select the headline model (`best`), Tier A (`classical`), Tier B (`charcnn`), or Tier C (`transformer`, DistilBERT).
- `-t <float>` / `--threshold <float>`: override line score threshold `t`.
- `-g <float>` / `--gap <float>`: override vertical box-merge gap multiplier `g`.
- `--ocr-config <path>`: override OCR settings (default: `config/ocr_frozen.json`).

**Outputs written to `--out results/demo_out`:**
1. **`<stem>_annotated.png`**: Original image with a top summary banner (`count`), red boxes + score pills on flagged OCR lines, and numbered bounding boxes (`#0`, `#1`, ...) on merged dark-pattern instances.
2. **`<stem>.json`**: Full detection payload containing `count`, `flagged_lines` (`line_id`, `text`, `score`, `bbox`, `instance_id`), merged `instances`, all OCR `lines` with scores, `model_id`, and `thresholds` (`{t, g}`).
3. **`summary.csv`**: CSV table with columns `image,count,flagged_texts_joined`.
4. **Printed stdout table**: Prints the active model, `t`/`g`, a per-image `Image | Count | Flagged Texts` summary table, and total instances found.

---

## 3. Test a Folder of Screenshots

Supported formats: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tif`, `.tiff` (sorted alphabetically; non-recursive).

```bash
# Linux / macOS
.venv/bin/python -m darklens.detect path/to/screenshots_folder --out results/batch_out
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m darklens.detect path\to\screenshots_folder --out results\batch_out
```

The model loads once per run. Each image gets `<stem>_annotated.png` and `<stem>.json` in `--out`, and the batch summary is saved at **`<out_dir>/summary.csv`** (e.g., `results/batch_out/summary.csv`).

---

## 4. Re-Run Full Evaluation on Labelled Data

`scripts/run_final_eval.py` evaluates all frozen tiers on the held-out test splits. It verifies `FROZEN.lock` SHA-256 hashes before touching test data and logs every invocation to `results/test_access_log.csv`.

```bash
# Linux / macOS
.venv/bin/python scripts/run_final_eval.py --dataset contextdp
.venv/bin/python scripts/run_final_eval.py --dataset d1
.venv/bin/python scripts/run_final_eval.py --dataset indian
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe scripts\run_final_eval.py --dataset contextdp
.\.venv\Scripts\python.exe scripts\run_final_eval.py --dataset d1
.\.venv\Scripts\python.exe scripts\run_final_eval.py --dataset indian
```

Optional flags: `--skip-latency` (skip runtime/memory benchmarking on `contextdp`), `--n-boot 2000`, `--bench-only`, `--labels-dir <path>`.

**Where results land:**
- **Tables**: `results/tables/` (`contextdp_test_main.csv`/`.tex`, `d1_test_main.csv`/`.tex`, `indian_test_main.csv`/`.tex`, `indian_per_app.csv`, `runtime_latency.csv`, etc.).
- **Figures**: `results/figures/` (PNGs at >= 200 dpi with matching `.csv` data beside each figure, plus `results/figures/index.md`).
- **Per-run artifacts & index**: `results/runs/<run_id>/` and `results/INDEX.csv`.

---

## 5. Add New Labelled Screenshots & Re-Score

1. **Add screenshots** under `indian_screens/<app_name>/` (or `indian_screens_web/<app_name>/`).
   > **Privacy**: `indian_screens/` is gitignored and holds personal screenshots. Keep it local—never commit or upload its contents.
2. **Cache frozen OCR** (skips already-cached JSONs unless `--overwrite` is passed):
   ```bash
   # Linux / macOS
   .venv/bin/python scripts/prepare_indian.py
   ```
   ```powershell
   # Windows (PowerShell)
   .\.venv\Scripts\python.exe scripts\prepare_indian.py
   ```
3. **Label in the offline web UI** (writes JSON labels to `labeling/labels/<app>/<stem>.json`, or `labeling/labels_<name>/` with `--labeller <name>`):
   ```bash
   # Linux / macOS
   .venv/bin/python -m darklens.labeling_server --images indian_screens --port 8765
   ```
   ```powershell
   # Windows (PowerShell)
   .\.venv\Scripts\python.exe -m darklens.labeling_server --images indian_screens --port 8765
   ```
4. **Re-score the Indian-app split**:
   ```bash
   # Linux / macOS
   .venv/bin/python scripts/run_final_eval.py --dataset indian
   ```
   ```powershell
   # Windows (PowerShell)
   .\.venv\Scripts\python.exe scripts\run_final_eval.py --dataset indian
   ```
   (Pass `--labels-dir labeling/labels_<name>` if you used a custom `--labeller`.)

---

## 6. Retrain Each Model Tier

Training scripts skip already-completed runs that have a `DONE` marker; pass `--force` to retrain from scratch. Note that overwriting `models/<tier>/best/` changes SHA-256 hashes tracked by `FROZEN.lock`.

Observed total CPU runtimes on this machine:
- **Tier A (`darklens.classical`, TF-IDF + ComplementNB/LR, 8 configs)**: ~8 min
- **Tier B (`darklens.charcnn`, CharCNN, 4 configs x 3 seeds)**: ~8 min
- **Tier C (`darklens.transformer`, DistilBERT, 4 configs)**: ~86 min

```bash
# Linux / macOS
.venv/bin/python -m darklens.classical --force
.venv/bin/python -m darklens.charcnn --force
.venv/bin/python -m darklens.transformer --force
```

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m darklens.classical --force
.\.venv\Scripts\python.exe -m darklens.charcnn --force
.\.venv\Scripts\python.exe -m darklens.transformer --force
```

To benchmark DistilBERT speed on your CPU without full training, run `.venv/bin/python -m darklens.transformer --benchmark-only`.

---

## 7. Which Three Numbers to Look at First

See [docs/METRICS_GLOSSARY.md](docs/METRICS_GLOSSARY.md) for full definitions and pitfalls. Focus on these three headline numbers first:

1. **Line PR-AUC vs. prevalence** (`pr_auc` vs. positive line share):
   - Random / no-skill PR-AUC equals the positive prevalence (~`0.040` on ContextDP-test).
   - **Bad**: near prevalence (no better than guessing). **Good**: substantially above prevalence (e.g., `0.52`–`0.66` on ContextDP-test; `0.50` for Tier A on Indian-app). Note: `> 0.98` on a real-screenshot test set is a warning sign for leakage or a bug.
2. **Line F1 at operating threshold `t`** (`f1_at_t`):
   - Avoids the accuracy trap (where predicting "all negative" yields ~96% accuracy but 0% recall).
   - **Bad**: high accuracy with `f1_at_t` near `0` or precision collapsing from false alarms. **Good**: `0.45`–`0.60+` alongside low false-positive rate (e.g., `0.583` for Tier A on ContextDP-test; `0.476` on Indian-app).
3. **Count MAE vs. zero-baseline MAE** (`count_mae` vs. `always_zero`):
   - Average absolute error in dark-pattern count per screenshot. Always compare against answering `0` on every screen (`0.576` on ContextDP-test).
   - **Bad**: `count_mae >= zero-baseline MAE` (skill score `<= 0`). **Good**: clearly below zero baseline (e.g., `0.364` on ContextDP-test, skill score `0.368`).

---

## 8. Troubleshooting

- **Tesseract not found (`TesseractNotFoundError`)**: Install Tesseract OCR for your OS (Section 1), ensure `tesseract` / `tesseract.exe` is on `PATH`, and confirm with `tesseract --version`.
- **Non-English text / dropped lines**: Frozen OCR (`config/ocr_frozen.json`) uses `"lang": "eng"`, drops words with confidence `< 30`, drops lines shorter than `4` characters or with `>= 50%` non-ASCII letters (`dropped_non_ascii`), and replaces `₹` with `Rs`. Non-English screens will drop lines unless you supply a custom `--ocr-config`.
- **Dark-mode screenshots**: `"preprocess": "rule"` automatically inverts screenshots whose mean grayscale luminance is `< 0.4` (`invert_if_mean_luminance_lt`) and upscales images narrower than `1200px` by `2x`. If a dark/high-contrast screenshot still misses text, inspect `lines` in `<stem>.json` or test `--ocr-config` with `"preprocess": "none"`.
- **Empty results (`count = 0`)**: Open `<stem>.json` to check whether `lines` is empty (OCR missed text, e.g., low-resolution thumbnail) or `lines` has text whose `score` fell just below `t` (`0.999995` for Tier A). Try lowering `-t` (e.g., `-t 0.99` or `-t 0.5`) or testing `--model transformer`.
- **Slow CPU runs (DistilBERT vs. Classical)**: On CPU, Tier C (`transformer`) averages ~1.22 s/screen (~839 MB peak RSS) vs. ~0.87 s/screen (~228 MB peak RSS, < 3 ms model scoring after OCR) for Tier A (`best` / `classical`). Use `--model best` (or `classical`) for fast batches, and pass `--skip-latency` to `run_final_eval.py` when timing benchmarks are not needed.
