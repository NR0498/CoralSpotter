# CoralSpotter model-first rebuild

The unused root-level Streamlit application, synthetic data, and saved prototype models were removed after checking the active pipeline's imports and file references. They remain in Git history at commit `efe039b`; the historical README is retained under `reference/`. This pipeline never loads those models or uses those images for evaluation. Use the requirements files in this directory; the old root `pyproject.toml` and `uv.lock` described the removed prototype.

## Dataset milestone

Core Coralscapes files are stored in `data/coralscapes/` relative to this directory. `download-manifest.json` pins the source commit and records checksums. The publisher's dataset card and label dictionaries are preserved alongside the dataset. The dataset is Apache-2.0; attribution is to Jonathan Sauder, Viktor Domazetoski, Guilhem Banc-Prandi, Gabriela Perna, Anders Meibom, and Devis Tuia, *The Coralscapes Dataset: Semantic Scene Understanding in Coral Reefs* (2025), https://arxiv.org/abs/2503.20000.

From the repository root in PowerShell:

```powershell
py -3.10 -m venv .venv-model
.venv-model/Scripts/python -m pip install -r rebuild/requirements-data.lock.txt
.venv-model/Scripts/python rebuild/download_dataset.py
.venv-model/Scripts/python rebuild/audit_dataset.py
.venv-model/Scripts/python -m pytest rebuild/test_data.py
```

`audit-report.json` contains measured class pixel counts, sites, duplicate pairs, and errors. `dataset_walkthrough.ipynb` displays actual training photographs, correct masks, and overlays. `dataset-preview.jpg` is a rendered three-example preview. Black mask regions are unlabeled (ID 0), not the background category (ID 13).

The audit found one exact duplicate pair within test (`test:254`, `test:256`). Official splits remain unchanged for reproducibility. This slightly repeats one image in aggregate test metrics; report the duplication whenever reporting those metrics. No exact duplicate leakage or shared site IDs was found between splits. A later 32×32-thumbnail near-duplicate check (2026-11-23, see "Closing the loop") found no cross-split near duplicates; it found one within-train near-duplicate pair (train:502/train:547).

## Training milestone

```powershell
.venv-model/Scripts/python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
.venv-model/Scripts/python -m pytest rebuild -q
.venv-model/Scripts/python rebuild/train.py --tiny --steps 100
.venv-model/Scripts/python rebuild/train.py --epochs 20 --batch-size 2 --crop 512
```

The tiny command repeatedly trains on four fixed 512-pixel crops. Its gate requires crop mean IoU of at least 0.5 and falling loss. This is a pipeline learning test, not a measure of generalization. Full training refuses to start without a passing audit and tiny report. Validation chooses the best checkpoint; the test split is never used by training. Checkpoints include label mapping, dataset revision, normalization, training configuration, and validation metrics. All checkpoints start with `release_approved: false`.

Model output channels 0–38 map to dataset IDs 1–39. Mask ID 0 is excluded from loss and metrics. Image input is PIL RGB, normalized with ImageNet mean/std. Full validation resizes to fit 1024×512, preserving aspect ratio, then restores logits to original mask dimensions. BatchNorm statistics are frozen to permit batch size 1 and stable small-batch training.

Frontend design and deployment remain gated on model evaluation. Upload contribution collection and retraining are later milestones. No deployed service or validated model is claimed by the data milestone.

## Optional global-shuffle experiment

The default remains `--shuffle buffer`, preserving the historical 64-image-buffer behavior. The verified global cache can now be selected explicitly:

```powershell
.venv-model/Scripts/python rebuild/train.py --shuffle global --epochs 10 --batch-size 2 --crop 512 --seed 42
```

This starts a fresh experiment from pretrained weights. It does not resume an earlier checkpoint. The existing verified training cache is reused at `rebuild/.cache/global-loader-prototype.sqlite3`; `--global-cache PATH` can select another compatible cache. Missing or incompatible caches fail before model initialization, without silently falling back to another shuffle method. In a fresh checkout, prepare and verify the cache using `rebuild/verify_global_loader.py` after downloading/auditing data and running `rebuild/audit_ordering.py`.

Global mode uses `Random(seed + zero_based_epoch)` independently of crop augmentation. Consequently the crop sequence differs from the historical shared-RNG buffer run. Architecture, loss, learning rate, crop policy, batch size, and official splits stay the same. `run-config.json`, checkpoint metadata, and per-epoch order files record provenance. The order-file SHA-256 is stored in history and checkpoints. Validation stays sequential, and test images remain outside training.

Epoch summaries include `amp_skipped_updates`: mixed-precision gradient scaling can skip early overflow updates while reducing its scale. Persistent skips warrant investigation; an epoch with no optimizer updates fails instead of reporting success. The short GPU integration check (`rebuild/check_global_training.py`) exercises two disposable updates with batch sizes two and one; it is not an accuracy experiment and leaves no trained weights.

## Inference and dashboard data

These are built on the existing validation-selected checkpoints. Nothing here trains, evaluates on test, or changes `release_approved`.

```powershell
.venv-model/Scripts/python -m pip install -r rebuild/requirements-serve.lock.txt
.venv-model/Scripts/python rebuild/export_dashboard_data.py           # writes rebuild/dashboard-data/
.venv-model/Scripts/python rebuild/predict.py rebuild/artifacts/20260924-073711/best.pt photo.jpg --output out/
.venv-model/Scripts/python rebuild/serve.py                            # http://127.0.0.1:8000/docs
```

`predict.py` uses the same preprocessing as validation: EXIF rotation applied, RGB, shrunk to fit 1024×512, logits resized back. On three validation images its labels matched the evaluation code pixel for pixel. Output masks are capped at 2048 px on the long side (`--output-max-side`). Each prediction reports per-category area, coral cover, uncalibrated confidence, and warnings. The model is unapproved, so every response says so. The service handles one inference at a time and rejects uploads over 25 MB or 40 MP. The data format the dashboard consumes is in [DASHBOARD_DATA.md](DASHBOARD_DATA.md).

### ONNX bundle (torch-free deployment)

```powershell
.venv-model/Scripts/python -m pip install -r rebuild/requirements-export.txt
.venv-model/Scripts/python rebuild/export_onnx.py rebuild/artifacts/20260924-073711/best.pt --output rebuild/onnx/20260924-073711
.venv-model/Scripts/python rebuild/onnx_predict.py rebuild/onnx/20260924-073711 photo.jpg --output out/
.venv-model/Scripts/python rebuild/serve.py --onnx rebuild/onnx/20260924-073711
```

The export compares ONNX Runtime with PyTorch on five validation images and writes the result to `verification.json`. For the epoch-19 model: label agreement 99.9996% at the same resolution, at least 99.65% against full-resolution evaluation, maximum confidence difference 6e-6, file size 44 MB. Predictions come out at model-input resolution. `onnx_predict.py`, `inference_core.py` and `serve.py --onnx` import neither PyTorch nor pyarrow. Their deployable dependencies are in `requirements-onnx(.lock).txt` (about 120 MB installed). Deployment and design guidance is in [../DESIGN_NOTES.md](../DESIGN_NOTES.md).

## Resumable training and LR schedule

Every full-training epoch now writes `last.pt` next to `best.pt`. It holds the model, AdamW, AMP scaler, LR scheduler, Python/NumPy/torch/CUDA RNG state, history and best score, so the final epoch is kept even when it isn't the best. Both files are written atomically (`*.partial`, then renamed). `last.pt` is about 127 MB.

```powershell
# Continue an interrupted run (settings come from the checkpoint):
.venv-model/Scripts/python rebuild/train.py --resume rebuild/artifacts/<run>/last.pt
# Extend a finished constant-LR run, e.g. 20 -> 30 epochs, without repeating epochs:
.venv-model/Scripts/python rebuild/train.py --resume rebuild/artifacts/<run>/last.pt --epochs 30
# Poly-decay experiment (default stays --lr-schedule constant for comparability):
.venv-model/Scripts/python rebuild/train.py --shuffle global --epochs 20 --lr-schedule poly --warmup-steps 500 --seed 42
# Two-minute pipeline check on 8 train / 4 validation images (artifacts/smoke-*; never a candidate):
.venv-model/Scripts/python rebuild/train.py --smoke --epochs 2
```

`--lr-schedule poly` multiplies the base LR (`--lr`, default 3e-4) by `(1 - progress)^0.9` for each real optimizer update, after a linear warm-up of `--warmup-steps`. Updates skipped by AMP do not advance the schedule. A poly run can only be resumed with its original `--epochs`, because changing the total would reshape the schedule. Resume also refuses a mismatched data-order provenance. History records `learning_rate_end` per epoch. Checkpoints written before this change lack optimizer, scaler and RNG state. They can still be served, evaluated or fine-tuned, but cannot be resumed exactly.

## Rare-class weighting (optional)

```powershell
.venv-model/Scripts/python rebuild/train.py --shuffle global --epochs 20 --lr-schedule poly --warmup-steps 500 --class-weights inv-sqrt --seed 42
```

`--class-weights inv-sqrt` weights cross-entropy (main and auxiliary heads) by 1/sqrt(training pixel frequency) per class. The frequencies come from the audited `pixel_counts_by_raw_id` for the train split; raw ID 0 is excluded and validation/test counts are never used. Weights are scaled so the pixel-weighted mean is exactly 1, then capped at `--class-weight-max` (default 10); the scale is found by bisection so the cap and the mean hold together. On Coralscapes this gives background 0.44, sand 0.83, branching alive 2.8, other coral dead 4.5, anemone 7.8, and the 6 rarest classes at the cap. The weights and their source are stored in `run-config.json` and both checkpoints (`metadata.loss`). Resume refuses to continue if recomputed weights differ. The default `none` is the historical unweighted loss. Weighted losses are not numerically comparable with unweighted ones; compare validation metrics instead.

## Local dashboard, production model and growing dataset

```powershell
.venv-model/Scripts/python rebuild/promote.py          # once training finishes: select, test once, export ONNX
.venv-model/Scripts/python rebuild/serve.py            # http://127.0.0.1:8000/
```

`promote.py` shortlists the top complete runs by validation mean IoU. It scores each with and without horizontal-flip test-time augmentation (TTA) and keeps the best combination; test data never influences the choice. It then evaluates that single model on the test split once. Results are cached per checkpoint hash and TTA flag in `production/evaluations.json`, so repeating promote never re-scores test for the same model. The model is checked against `release-criteria.json`, and a verified ONNX bundle is written to `production/model/`. `production/production.json` records the selection evidence, test scores and criteria results, and `production/history.jsonl` logs every promotion. A model worse than the current production model is refused. The release criteria are a local showcase gate, not field validation; tighten them as needed.

`serve.py` with no model arguments serves the production ONNX bundle (torch-free) and the dashboard at `/`. The dashboard has three tabs:
- **Analyze**: upload a photo; see coral cover, overlay/mask/confidence views and per-category areas; send feedback.
- **Models**: the production model with its test scores and release checks, every run's metrics and curves, and per-category IoU.
- **Dataset**: growth of the contributed dataset, feedback counts, and a gallery with Accept/Reject review.

**Dataset growth.** With "Add this photo…" ticked (the default), each analysis is stored in `rebuild/contributions/` (SQLite plus files). The photo is re-encoded from pixels only, so EXIF and GPS data are discarded. The model's label map is kept as a *pseudo-label*, along with confidence, overlay and summary. Identical photos are de-duplicated and counted. Users can add a rating, mark wrong categories, and give site, depth, date and notes. Items start as `unreviewed`. Only reviewer-`accepted` items are exported (`python rebuild/contributions.py export --output rebuild/data/contributed`) to Coralscapes-shaped Parquet with `label_source: model_pseudo_label`. They are never mixed into the official validation or test splits. Review endpoints accept loopback clients only; add authentication before exposing the server beyond this machine.

### Interruption-proof experiment queue

```powershell
.venv-model/Scripts/python rebuild/run_queue.py --list   # which run folder each experiment maps to, and its progress
Start-Process .venv-model/Scripts/python.exe -ArgumentList '-u','rebuild/run_queue.py' -WindowStyle Hidden   # detached
```

`run_queue.py` runs its fixed experiment list (global shuffle with poly LR, then the same with inv-sqrt class weights; 20 epochs, seed 42) to completion. It matches each experiment to an existing run folder by recorded configuration, resumes incomplete runs from `last.pt`, skips finished ones and starts missing ones. It is safe to re-run after a reboot or closed terminal. Progress goes to `artifacts/queue.log` and `artifacts/train-<name>.log`. Launching it with `Start-Process` keeps training alive when the terminal or Claude session that started it closes.

## Closing the loop: corrections and training on contributions

1. **Correct** in the dashboard. After an analysis is added to the dataset, use "Edit mask" to paint any category, or "Unlabelled" for unsure areas, over the prediction, then save. The item becomes `human_corrected` (`corrected_label.png`, raw IDs 0–39 at mask resolution).
2. **Review** in the Dataset tab (Accept/Reject), or with `python rebuild/contributions.py review <id> accepted`.
3. **Export**:
   ```powershell
   .venv-model/Scripts/python rebuild/contributions.py export --output rebuild/data/contributed
   ```
   - Only accepted items are exported. Corrected masks are used when present.
   - For pseudo-labels, pixels of categories marked wrong become ID 0 (ignored by the loss).
   - Labels are resized to the photo with nearest-neighbour.
   - Any item that exactly or nearly matches a Coralscapes image in *any* split is excluded. The match uses a decoded-pixel SHA-256 or a 32×32 thumbnail mean absolute difference below 6. The index is built once per dataset revision into `.cache/coralscapes-index.npz` (about 6 minutes).
   - `manifest.json` records label sources, exclusions and the duplicate-check method.
4. **Train** with the export added to the training stream only:
   ```powershell
   .venv-model/Scripts/python rebuild/train.py --shuffle global --epochs 20 --lr-schedule poly --warmup-steps 500 --seed 42 --extra-train rebuild/data/contributed
   ```
   - Contributed rows are inserted at seeded positions in each epoch; the Coralscapes order is unchanged.
   - Provenance is stored in run-config, `data_order.extra_train` and the checkpoints: manifest and shard SHA-256, item count and label source. An extra-data run therefore cannot be resumed against a different export.
   - The loader refuses exports without the duplicate check. Validation and test remain pure Coralscapes, so scores stay comparable with earlier runs.

**Duplicate-check calibration (2026-11-23).** 200 JPEG/resized variants (quality 60–92, ¼–1× scale) of 50 validation/test images were all detected; the worst distance was 0.65 against a threshold of 6. Across all 2,075 Coralscapes images, only two pairs fall below 6: the known exact duplicate test:254/test:256 (0.00) and a near-duplicate *within training*, train:502/train:547 (4.58). The closest genuinely different pair is 9.83. At this fingerprint resolution there are no near-duplicates across splits.

## Static site for Vercel (model runs in the browser)

```powershell
.venv-model/Scripts/python rebuild/export_dashboard_data.py
.venv-model/Scripts/python rebuild/build_web.py            # -> rebuild/web-dist (uses production/model if promoted)
cd rebuild/web-dist; vercel deploy                          # preview; add --prod for production
```

`build_web.py` assembles a static site (about 49 MB, mostly the 44 MB ONNX model) with:
- the dashboard in **browser mode**;
- `browser-inference.js` running the model with onnxruntime-web 1.20.1 from jsdelivr, pinned to match the Python onnxruntime used for verification;
- the model bundle (`model/`), the run data and `production.json` (`data/`);
- `vercel.json` with cache headers for the model and data plus basic security headers.

No Python runs on Vercel and photos never leave the visitor's device. Preprocessing mirrors `inference_core.py`: EXIF orientation via `createImageBitmap`, shrink to fit 1024×512, ImageNet normalisation. The result has the same shape as `/predict`.

Measured on a validation photo in headless Edge: **98.8% pixel agreement** with Python ONNX Runtime, and coral cover 4.14% against 3.90%. The difference comes from canvas resizing compared with Pillow's bilinear resize. Time was 5.1 s for the first analysis, single-threaded WebAssembly; multi-threading turns on automatically if the site is served cross-origin isolated.

The Dataset tab, feedback and mask editing need `serve.py` and are hidden in this build. A public deployment that collects contributions needs a hosted backend: object storage for photos and masks, a database for records, and authentication for review. The same `app.js` serves both modes; `window.CORALSPOTTER_CONFIG.mode` is `api` (default) or `browser`.

## Current production model and results (2026-11-26)

| Run | Settings | Best epoch | Val mean IoU | Coral P / R | Classes > 0 |
|---|---|---|---|---|---|
| 20260924-073711 | global, constant LR | 19 | 17.6% | 82.1% / 56.3% | 28/39 |
| 20261121-011001 | global, poly LR (warm-up 500) | 20 | 21.2% (21.4% with TTA) | 78.9% / 71.7% | 29/39 |
| **20261125-111418** | global, poly LR, inv-sqrt class weights | 20 | 23.4% (**24.0% with TTA**) | 72.5% / 77.0% | 34/39 |

`promote.py --top 2` selected 20261125-111418 with flip TTA on validation, then evaluated it once on test: **mean IoU 33.8%**, coral precision 70.1%, recall 80.9%, pixel accuracy 71.0%, all 39 categories above zero. ONNX/PyTorch label agreement was 100.00%. Release checks: 4 of 6 pass.
- **Coral precision 72.9% is below 75%.** This is a real trade-off: class weighting finds more coral but marks more non-coral as coral. The poly run without weights has 79.3% precision but lower IoU and recall.
- **The validation–test gap is 9.7 points.** The check is two-sided, but here test is *higher*, which is not overfitting. Two causes:
  1. Seagrass and turbinaria have no validation pixels, so any prediction of them scores IoU 0 and still counts in the validation mean.
  2. Test contains far more categories the model handles well; for example algae-covered substrate is 10.3% of test pixels against 1.9% of validation (IoU 0.52 vs 0.18).

  A one-sided rule (fail only when test < validation − 4) is proposed but not applied without approval.

Treat validation as the conservative estimate; it is small (166 images) and differs in category mix.

### Windows logon task

The scheduled task **"CoralSpotter training queue"** (current user, 2 minutes after logon) runs `pythonw rebuild\run_queue.py` from the project folder. It resumes any unfinished experiment after a reboot and exits immediately when all runs are complete; it was verified once by triggering it manually (exit code 0, both runs skipped). Manage it with `Get-ScheduledTask -TaskName 'CoralSpotter training queue'`, `Disable-ScheduledTask …` or `Unregister-ScheduledTask …`. The dashboard server is not started automatically; run `python rebuild/serve.py` when needed.

## Dashboard redesign: field-guide edition (2026-11-27)

The dashboard (`rebuild/dashboard/`) is a no-build static site in a cream, reef-green and sunlit-yellow field-guide style (Newsreader, IBM Plex Sans and IBM Plex Mono). It was designed in Claude Design first; that project holds the Home and Analyze Pipeline pages. It is split into modules:

| File | Role |
|---|---|
| `core.js` | config (`api`/`browser` mode), helpers, cached data, routing, model badge |
| `home.js` | Home: what CoralSpotter does, live headline numbers, the 7-step pipeline, the 39-category field guide, training story, limits |
| `analyze.js` | Analyze: the live pipeline timeline, annotated field notes, feedback, mask correction |
| `models.js`, `dataset.js` | production model and runs; contributed dataset (server mode only) |
| `categories.js` | field-guide notes and groups for all 39 categories |
| `browser-inference.js` | `CoralSteps` (decode, resize, normalise; used in both modes) and `CoralBrowser` (onnxruntime-web) |

**Live pipeline (Analyze).** Each stage card appears as it finishes, with a measured time, a monospace tensor readout and an image:
1. decode, with EXIF orientation;
2. resize to fit 1024×512;
3. normalise, showing each channel and its mean;
4. the model, showing the input and its mirror for flip TTA, with a live timer;
5. the softmax confidence heatmap;
6. the argmax label mask;
7. annotated field notes.

Stage 7 draws region outlines and up to 10 numbered markers at the densest area of each category; algae-covered substrate and seagrass are always marked when present. It adds a legend with field-guide notes, group, area and confidence. Hovering a legend row highlights that category. Fill, outline and view controls are available, as is a PNG download. In server mode, mask correction and feedback follow. Stages 1–3 run in the page in both modes. Stage 4 runs on the server (`/predict` now also returns raw `images.labels`) or in the browser. A 140 ms pause between stages only paces the display; the times shown are measured compute times.

**Verified** with headless Edge, driven over the DevTools protocol so the screenshot waits for completion:
- Server mode: all 7 stages finish on a validation photo, with 10 markers, 20 legend rows, and the editor and feedback present; no console errors.
- Browser (Vercel) mode: all 7 stages finish fully client-side in about 8 s, including the model download; editor, feedback and the Dataset page are hidden.

`build_web.py` copies every dashboard module and injects the browser config at the `<!-- coralspotter:config -->` marker; files starting with `_` are skipped.

**Release criteria (owner request, 2026-11-26).** The coral-precision mark was lowered from 75% to 70%, and the generalisation check became one-sided: it fails only if test is more than 4 points *below* validation. Re-promotion reused the cached validation and test results, so test was not re-scored. All 6 checks now pass, and promotion writes `release_approved` into the bundle's `model.json` so the server and browser badges agree.

## Online storage and reviewer login (cloud mode, 2026-11-27)

`build_web.py --cloud` adds **Clerk** sign-in and hosted contributions on **Supabase** (Postgres records and a private Storage bucket) through a **FastAPI function on Vercel** (`rebuild/cloud/`). Owner decisions: Clerk for login, Supabase for storage, and signed-in users only for contributing.
- Signed-in users can contribute and can rate or correct their own items.
- Users with Clerk public metadata `role: reviewer` can accept or reject any item.
- Browser inference is unchanged.

Setup, environment variables, the security model and the training export (`python -m cloud.export_accepted`) are in [cloud/README.md](cloud/README.md); the database schema is [cloud/schema.sql](cloud/schema.sql). Local `serve.py` mode (SQLite store) is unchanged.
