# Dashboard data contract (schema_version 1)

Two sources feed the dashboard: **static run data** exported from training artifacts, and the **live API** for predictions on uploaded photos. Every JSON object carries `schema_version`. Fields are only added within a version. Renames and removals bump the version. Design guidance (wording, deployment, UX) is in [../DESIGN_NOTES.md](../DESIGN_NOTES.md).

Label IDs everywhere are **raw dataset IDs 1–39** (`labels.json`). ID 0 (unlabeled) is never predicted or scored. All model scores come from the **validation** split. No test-split numbers exist yet.

## Static export: `python rebuild/export_dashboard_data.py`

The export writes to `rebuild/dashboard-data/` (use `--output` to change this). It is read-only on `artifacts/` and fails if a `best.pt` disagrees with its `history.json`. Re-run it after each training run.

| File | Contents |
|---|---|
| `manifest.json` | `generated_at`, dataset name/revision/split sizes/citation, `candidate_run`, `run_count`, `limitations[]` (display these), `files[]` |
| `labels.json` | `[{id, name, color:[r,g,b], is_coral}]` × 39, the official Coralscapes palette |
| `runs.json` | `{candidate_run, runs:[RunSummary]}` |
| `runs/<run_id>.json` | `RunSummary` + `curves`, `best_classes`, `best_confusion_matrix` |
| `examples/<run_id>/` | `train.jpg`, `validation.jpg`, `summary.json`: fixed review sheets (photo / annotation / prediction) when they exist |

**RunSummary**: `run_id`, `started` (ISO, local time), `epochs`, `best_epoch`, `shuffle` (`buffer`/`global`), `architecture`, `config{epochs,batch_size,crop,seed,shuffle,lr,lr_schedule,warmup_steps,class_weights,class_weight_max}` (older runs are filled with their historical values: lr 3e-4, `constant`, 0, `none`), `best{mean_iou, coral_precision, coral_recall, pixel_accuracy, positive_iou_classes}`, `total_seconds`, `has_checkpoint`, `release_approved`, `has_examples`.

`candidate_run` is the run with a checkpoint and the highest best-epoch validation mean IoU. It is not a release decision; check `release_approved`.

**curves[]** (one per epoch): `epoch, mean_loss, mean_iou, coral_precision, coral_recall, epoch_seconds, amp_skipped_updates, sampled_train_coral_fraction, peak_gpu_mb, learning_rate_end`. Older runs have `null` for metrics they did not record (`learning_rate_end` is `null` for every run before 2026-11-21; those used a constant 3e-4).

**best_classes[]** (39 entries): `id, name, is_coral, iou, precision, recall, annotated_pixels, predicted_pixels`. A value is `null` when it is undefined (for example, a class absent from validation), which is different from `0`.

**best_confusion_matrix**: `counts[39][39]`. Rows are annotated IDs, columns are predicted IDs, and index `i` is raw ID `i+1`. Normalise each row by its sum for per-class "where did these pixels go" views.

Coral precision/recall are grouped over the 19 coral IDs (`is_coral`), so the correct coral subtype is not required.

## Live API: `python rebuild/serve.py` (default http://127.0.0.1:8000)

The server serves `--onnx DIR` (torch-free), `--checkpoint`, `$CORALSPOTTER_CHECKPOINT`, or `candidate_run` from `runs.json`. CORS allows `localhost:3000` and `localhost:5173` by default; add more origins with `--cors-origin`. Interactive docs are at `/docs`.

| Endpoint | Returns |
|---|---|
| `GET /health` | `{status, device, model_version}` |
| `GET /model` | `ModelInfo` + `labels[]` |
| `POST /predict` (multipart `file`; query `images=true`, `output_max_side=2048`) | `PredictionSummary` (+ `filename`, + `images` when `images=true`) |
| `GET /dashboard-data/*` | The static export above, served as files |
| `GET /production` | `production.json` written by `promote.py` (404 until a model is promoted) |
| `POST /predict?contribute=true` | Also stores the analysis; the response gains `contribution: {id, created}` (`created=false` for a duplicate photo) |
| `GET /contributions/stats` | `{total, by_status{unreviewed,accepted,rejected}, by_rating{correct,partly,wrong}, with_feedback, mean_coral_cover, submissions, daily[{day,count}], label_source}` |
| `GET /contributions?limit&offset&status` | `{items:[Contribution]}`, newest first, `limit` ≤ 200 |
| `GET /contributions/{id}` and `/{id}/{thumb.jpg,overlay.jpg,photo.png,pseudo_label.png,confidence.png}` | One item and its files |
| `POST /contributions/{id}/feedback` | JSON `{rating: correct|partly|wrong, wrong_category_ids:[1-39], notes, site, depth_m, captured_on}` → Contribution |
| `POST /contributions/{id}/label` | Body: PNG (any mode; first channel used) at the pseudo-label size, values 0–39 (0 = unlabelled) → Contribution with `label_source: human_corrected` |
| `POST /contributions/{id}/review` | JSON `{status: unreviewed|accepted|rejected}`; loopback clients only |
| `GET /` | The bundled dashboard (`rebuild/dashboard/`) |

**ModelInfo**: `model_version, architecture, checkpoint_sha256, dataset_revision, release_approved, validation{mean_iou, coral_precision, coral_recall}, inference_max_size`. ONNX adds `onnx_sha256` and `runtime`.

**PredictionSummary**:
- `model` (ModelInfo), `input{width,height}` (after EXIF rotation), `output{width,height,label_encoding}`
- `coral_cover_fraction`: share of output pixels predicted as any coral ID
- `coral_mean_confidence`: `null` if no coral is predicted
- `mean_confidence`, `low_confidence_fraction`, `low_confidence_threshold` (0.5): confidence is the max softmax probability per pixel. It is uncalibrated, so show it as relative and do not call it a probability of correctness
- `categories[]`: `{id, name, color, is_coral, area_fraction, mean_confidence}`, sorted by area, predicted classes only
- `warnings[]`: show these to users (unapproved model, mostly low confidence, small image)
- `elapsed_seconds`, `device`, `runtime` (`pytorch` or `onnxruntime`)
- `images` (optional): `mask` (PNG, palette colours), `overlay` (JPEG, 50% blend), `confidence` (PNG greyscale, 255 = 1.0), all as `data:` URIs at the output size

Output resolution differs by runtime. PyTorch returns the original size, capped at `output_max_side`. ONNX returns the model-input size (the photo shrunk to fit 1024×512), reduced further only if `output_max_side` is smaller. Read `output.width/height` instead of assuming a size.

Errors: `413` for uploads over 25 MB; `422` for an unreadable image, a side under 64 px, more than 40 MP, or `output_max_side` outside 64–4096.

## ONNX bundle (`export_onnx.py`) for browser or serverless use

`model.onnx` takes input `image` (float32 1×3×H×W, preprocessed as described in `model.json → input.preprocess`) and returns `labels` (uint8 1×H×W, IDs 1–39) and `confidence` (float32 1×H×W). `model.json` holds `model` (ModelInfo + `onnx_sha256`), `labels`, `mean`, `std`, `inference_max_size` and `opset`. `verification.json` records agreement with PyTorch.

## CLI equivalent

`python rebuild/predict.py <best.pt> photo1.jpg ... --output out/` writes `<stem>.json` (same PredictionSummary), `.labels.png` (raw IDs), `.mask.png`, `.overlay.jpg` and `.confidence.png`. `python rebuild/onnx_predict.py <bundle_dir> photo.jpg --output out/` does the same without PyTorch.

## Contribution and production records

**Contribution**: `id` (32 hex), `created_at`, `updated_at`, `width`, `height`, `model_version`, `model_sha256`, `runtime`, `coral_cover`, `mean_confidence`, `status`, `rating`, `wrong_category_ids[]`, `notes`, `site`, `depth_m`, `captured_on`, `times_submitted`. Stored labels are model pseudo-labels, not annotations.

**production.json**: `run_id`, `epoch`, `tta`, `runtime`, `checkpoint_sha256`, `onnx_sha256`, `config`, `validation{mean_iou, coral_precision, coral_recall, pixel_accuracy, positive_iou_classes, per_class_iou[39]}`, `test{same + note}`, `onnx_verification`, `criteria[{description, threshold, value, observed, passed}]`, `release_approved`, `compared[{run_id, tta, ...validation}]`, `promoted_at`, `note`. ModelInfo gains `tta`. RunSummary gains `complete` (false while a run is still training).

Additions (2026-11-23): Contribution gains `label_source` (`model_pseudo_label` | `human_corrected`) and `corrected_at`. Stats gain `by_label_source`. Item files add `corrected_label.png` (404 until a correction is saved). The export manifest has `label_source` (`model_pseudo_label`, `human_corrected` or `mixed`), `items_by_label_source`, `dataset_duplicate_check{method, excluded{<split>_exact, <split>_near}}` and `wrong_category_pixels_set_unlabelled`.

Note (2026-11-26): a category with `annotated_pixels: 0` in validation can still have `iou: 0` (rather than `null`) when the model predicts it. Treat any category with zero annotated pixels as "not measured", whatever its IoU value. This applies to seagrass and turbinaria for the production model.

Additions (2026-11-27):
- `POST /predict?images=true` also returns `images.labels`, a greyscale PNG of raw label IDs 1–39 at the output size, used for client-side annotation and editing.
- `production.json` criteria use `max_test_shortfall_below_validation`, a one-sided check (`value` = validation − test, so a negative value means test is higher). `observed` is a readable sentence.
- The production bundle's `model.json` carries `model.release_approved` from promotion.
- Limitation text changed to "Run comparisons use the official validation split; only the promoted production model has a test score, evaluated once."

## Cloud API (`/api`, build_web.py --cloud)

All routes except `/api/health` require `Authorization: Bearer <Clerk session token>`.

| Route | Who | Notes |
|---|---|---|
| `GET /api/health` | anyone | `{status}` |
| `GET /api/me` | signed in | `{id, role: contributor|reviewer, can_review, contributions_today, daily_limit}` |
| `POST /api/contributions` | signed in | multipart `photo` (JPEG ≤ 2048 px), `labels` (PNG IDs 1–39), `confidence` (PNG 0–255), `summary` (PredictionSummary JSON); ≤ 4 MB; 429 over the daily quota → `{id, created}` |
| `GET /api/contributions/stats` | signed in | same shape as the local `/contributions/stats` |
| `GET /api/contributions?limit&offset&status` | signed in | items add `contributor_id`, `label_width/height`, `reviewed_by/at`, and signed `thumb_url`/`overlay_url` (10 min) |
| `GET /api/contributions/{id}` | signed in | one item |
| `POST /api/contributions/{id}/feedback` | contributor of the item or a reviewer | same body as local |
| `POST /api/contributions/{id}/label` | contributor of the item or a reviewer | PNG at `label_width×label_height`, IDs 0–39 |
| `POST /api/contributions/{id}/review` | reviewer | `{status}`; records `reviewed_by`, `reviewed_at` |

Errors: 401 (no or invalid session), 403 (role or ownership), 404, 413, 422 (validation), 429 (quota), 502 (storage unavailable; no upstream details).
