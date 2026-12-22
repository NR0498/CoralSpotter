# CoralSpotter dashboard design notes

These notes are for whoever designs the dashboard. They hold the facts, limits and wording rules the design has to respect. They are added to as the pipeline changes. Newest changes are in the log at the bottom.

Field-level data format: [rebuild/DASHBOARD_DATA.md](rebuild/DASHBOARD_DATA.md).

## 1. What the product is (and is not)

- It labels **every pixel** of a reef photo with one of **39 categories**: coral growth forms and genera, alive/bleached/dead condition, algae, sand, rubble, fish, people, transect tools, and so on. It is *segmentation*, not a box detector or a species identifier.
- **Do not claim species identification**, accuracy percentages beyond what the data provides, or "detects all coral".
- The current model is **experimental** (`release_approved: false`). Every prediction response includes a warning that says so. The UI must show it, for example as a persistent banner or badge, until a model is approved.

## 2. Deployment shape for Vercel

| Piece | Where | Notes |
|---|---|---|
| Dashboard frontend (Next.js / Vite) | Vercel | Static or SSR, as you prefer |
| Run/metrics data | Static JSON from `export_dashboard_data.py`, copied into the frontend (e.g. `public/data/`) or fetched from `/dashboard-data/*` | Small: about 100 KB of run JSON plus about 5 MB of example sheets |
| Photo inference, **option A (recommended for a showcase)** | **In the browser** with `onnxruntime-web` loading `model.onnx` | No server cost or cold start, and photos never leave the device. Costs: a **44 MB one-time model download** (cache it; show a progress bar), and speed depends on the visitor's device |
| Photo inference, option B | Vercel Python function, using `onnx_predict.py` + `requirements-onnx.txt` | Torch-free stack ≈ 120 MB + 44 MB model ≈ 165 MB, under Vercel's unzipped function limit. Expect a cold start of a few seconds; about 1.5–1.9 s/photo on CPU locally |
| Option C | Separate host (Docker on Render/Fly/HF Spaces) running `serve.py` | Only if a GPU or long-running server is wanted. Docker isn't needed for A or B |

- PyTorch (about 6.3 GB with CUDA) **cannot** run on Vercel. Only the ONNX bundle is deployable there.
- If using option A, the browser must do the preprocessing itself: shrink to fit **1024×512** (keep aspect ratio, bilinear), RGB/255, subtract mean `[0.485,0.456,0.406]` and divide by std `[0.229,0.224,0.225]`, NCHW float32. The model then returns `labels` (uint8, IDs 1–39) and `confidence` (float32), both at that reduced size. Everything needed is in `model.json`.

## 3. Data available to show

**Model/training story** (static export):
- Run list (5 runs so far) with mean IoU, coral precision/recall, pixel accuracy, epochs, and buffer vs global shuffle. `candidate_run` = current best (`20260924-073711`, epoch 19).
- Per-epoch curves: loss, mean IoU, coral precision/recall, epoch time, and learning rate (`learning_rate_end`; `null` for older constant-LR runs, so show those as a flat 3e-4 or omit them).
- Runs can now differ by LR schedule (`constant` / `poly`) and by loss weighting (`class_weights`: `none` / `inv-sqrt`). Run comparisons should show both along with the shuffle method. Loss values from weighted and unweighted runs are not comparable, so don't plot them on one loss axis; compare IoU and coral precision/recall instead.
- Category frequency is very uneven: background is 26% of training pixels and the rarest category is 0.025%. A "how rare is this category" indicator next to per-category scores helps explain why rare ones score poorly.
- Per-category IoU/precision/recall for the best epoch, plus the 39×39 confusion matrix (normalise rows for "where did these pixels go").
- Fixed review sheets (photo / annotation / prediction) for 4 train + 4 validation images per run.
- Dataset facts: Coralscapes, 1,517 training images, pinned revision, and a citation, which **must be displayed** (Apache-2.0 attribution).

**Per photo** (prediction): coral cover %, per-category area % with official colours, mean confidence, low-confidence share, warnings, and mask/overlay/confidence images.

## 4. Numbers and wording rules

- **Production model (2026-11-26):** validation mean IoU **24.0%**, coral precision 72.9%, coral recall 77.0%. Test (one-time) mean IoU **33.8%**, precision 70.1%, recall 80.9%. Read these from `/production` or `production.json`; don't hard-code them.
- **Validation is the conservative number.** Test scores higher because of category mix, not overfitting. If both are shown, label them clearly, and don't call the test number "accuracy".
- **Release status: not approved** (4/6 checks). Show the checks list; the two failures are coral precision below 75% and a validation–test gap check that flags test being *higher*.
- On validation, 4 categories with pixels still score zero: trash, other animal, sea urchin, dead clam. **Seagrass and turbinaria have no validation pixels.** Any prediction of them scores 0 there, so show them as "not measured" (the dashboard uses `annotated_pixels === 0`). On test, all 39 categories score above zero.
- The production model favours recall: it finds most coral but over-marks some non-coral as coral. Wording such as "may overestimate coral cover" is honest.
- "Coral precision/recall" counts **any coral as coral**. The coral *type* may still be wrong. Label it something like "coral vs not-coral".
- **Confidence is uncalibrated** (max softmax). Show it as relative (a heatmap, or "low/medium/high") and never as "X% sure" or "probability correct".
- `null` means *undefined* (for example, a category absent from validation) and is not the same as 0. Show it as "n/a" or "—".
- Run comparisons and per-category charts use the **validation** split. Only the production model has a test score (evaluated once). Never present test numbers for other runs.
- Show `manifest.json → limitations[]` somewhere visible, such as an "About the model" panel.
- Coral cover % is the share of **image pixels**, not seabed area. Perspective and photo framing affect it.

## 5. Visual details

- Use the **official Coralscapes palette** (`labels.json → color`) so masks match the dataset. Some colours are close together, so pair them with names or a hover legend. 19 categories are coral (`is_coral`). A coral / non-coral toggle or grouping helps.
- Masks are low-detail at the edges. Browser/ONNX output is at about 1024×512 even when the photo is larger, so scale it up with **nearest-neighbour** (CSS `image-rendering: pixelated`) to keep category edges crisp.
- An overlay opacity slider is useful. The API's overlay image is a fixed 50% blend, so for a slider, draw the mask over the photo client-side instead.
- Confidence map: 255 = most confident. Low-confidence regions (<0.5) are worth highlighting.

## 6. Upload UX and error states

- Accepted: any image Pillow can read (JPEG/PNG/WebP...). Phone EXIF rotation is handled.
- Rejected: over 25 MB (HTTP 413), unreadable files, sides under 64 px, or over 40 MP (HTTP 422, with a message safe to show).
- Warnings that may appear: experimental model; most pixels low-confidence (the photo may be unlike the training data); image small.
- The model was trained on underwater reef survey photos (Coralscapes). Aquarium, surface, drone or heavily filtered photos are out of scope. Say so near the upload button.
- Timing (local): GPU PyTorch about 0.4 s; CPU ONNX about 1.5–1.9 s; the API with images about 1.3 s (≈700 KB response) and without images about 0.5 s. Show a spinner or progress, plus model-download progress for in-browser inference.
- If photos are uploaded to a server (option B/C), add a privacy note. In-browser inference (A) keeps photos on the device.

## 7. Dataset growth from the dashboard (built 2026-11-23)

- Every analysis can be added to a local, growing dataset. The checkbox defaults to on; explain it right beside the upload control, as the current dashboard does.
- What's kept: the photo with EXIF/GPS removed, the model's mask (a **pseudo-label**), confidence, the summary, and optional feedback (rating, wrong categories, site, depth, date, notes).
- Wording: call these "contributed photos" or "model-labelled photos", **never "annotations" or "ground truth"**. Only reviewer-accepted items feed a training export, so show review status (unreviewed / accepted / rejected) everywhere photos are listed.
- Good things to show: total contributed photos, a growth-over-time chart, the share with feedback, the rating split, and an "awaiting review" count.
- Feedback ("mostly wrong" plus ticked wrong categories) is the most useful signal for the next training round. Make it a one-tap action right after a result.
- Duplicate uploads aren't stored twice (`created: false`, with a "this photo is already in the dataset" message).
- For Vercel, the local SQLite + files store must become hosted storage (for example Vercel Blob for files and Postgres for records), and review needs authentication.

### Mask correction (added 2026-11-23)

- After a contributed analysis, "Edit mask" lets people paint categories, or "Unlabelled" for unsure areas, over the prediction. A saved correction makes the item `human_corrected`, the most valuable kind of contribution for retraining.
- Design ideas for later: a category palette with swatches instead of a dropdown, keyboard shortcuts (`[`/`]` for brush size, `Ctrl+Z` for undo), and a "show only this category" toggle. Brushes are in mask pixels; the mask is 1024 px wide for typical photos.
- Label "corrected" items distinctly in galleries; the current dashboard uses a green "corrected" tag. Count them separately ("masks corrected by people"): they matter more than raw upload numbers.
- Explain to users that "Unlabelled" is better than guessing; training ignores those pixels.
- Contributions that duplicate a Coralscapes photo are silently left out of training exports. A dashboard could show "already in the benchmark dataset" if that's ever surfaced.

### Two runtime modes (added 2026-11-25)

- **Local / server mode** (`serve.py`): everything, including the dataset, feedback and mask correction.
- **Public / Vercel mode** (`build_web.py`): the model runs in the visitor's browser. Analyze and Models work; the Dataset tab explains that contributions need the server. Design for:
  - a **44 MB model download on first use**; show progress and reassure "one-time, cached";
  - about **5 s per photo** on a typical laptop (slower on phones), so keep a clear busy state;
  - a privacy message: "your photo is analysed on your device and never uploaded";
  - masks at most 1024×512, scaled up with nearest-neighbour.
- Browser and server results differ slightly (about 1% of pixels, at category edges) because image resizing differs. Don't present the two as bit-identical.

## 8. Production model and release status

- `GET /production` gives the promoted model's validation **and** one-time test scores, plus each release check with pass/fail. Show the checks; they explain "approved" better than a badge alone.
- `tta: true` means each photo is predicted twice (normal and mirrored) and averaged. It is slightly slower and slightly more accurate. Show it as a technical detail, not a headline.
- Release approval is a local showcase gate (`release-criteria.json`), not field validation. Keep the limitations panel visible even when the model is approved.

## 9. Implemented design: field-guide edition (2026-11-27)

The dashboard now uses the field-guide design. It was first designed in Claude Design (project "CoralSpotter — Field Guide Dashboard", pages `Home.dc.html` and `Analyze Pipeline.dc.html`), then built into `rebuild/dashboard/`. Note that the standalone Claude Design connector stops working on 2026-12-14, so the code in the repo is the source of truth.

- **Palette (oklch):**

  | Token | Value |
  |---|---|
  | paper | 0.972 0.018 95 |
  | card | 0.99 0.01 95 |
  | ink | 0.24 0.035 155 |
  | muted | 0.45 0.035 150 |
  | line | 0.86 0.025 110 |
  | reef green | 0.42 0.085 158 |
  | reef-soft | 0.92 0.04 150 |
  | sun yellow | 0.86 0.15 95 |
  | sun-soft | 0.95 0.07 95 |
  | sun-ink | 0.36 0.08 85 |
  | error | 0.5 0.15 30 |

  Yellow marks the *current* step, key numbers and the production model; green marks completed steps and primary actions.
- **Type:** Newsreader for headings and big numbers, IBM Plex Sans for UI, IBM Plex Mono for tensor shapes, timings and eyebrows. Fonts load from Google Fonts, with system fallbacks when offline.
- **Audience:** ML learners and portfolio reviewers. Technical readouts are visible on every stage, each with a one-sentence plain explanation.
- **Pages:** Home, Analyze, Models, Dataset (server mode only). Routing uses URL hashes (`#home`, `#analyze`, …).
- **Annotated image:** numbered markers sit at the densest area of each category (top 10 by area; algae and seagrass always when present). Outlines are drawn in ink. The legend explains each category from `categories.js`. Algae wording: one category, *where* algae grow, not which species.
- **Category colours** stay the official Coralscapes palette inside images and swatches. The field-guide palette is for the interface only.
- **Ideas not yet built:**
  - a "replay pipeline slowly" control;
  - per-class probability maps for the top 3 categories (needs extra model outputs);
  - a dark theme;
  - keyboard shortcuts in the mask editor.

## 10. Sign-in and hosted contributions (cloud mode, 2026-11-27)

- The nav shows **Sign in**, or the user's name plus a role chip (`reviewer` chip in green) and **Sign out**. Hovering the chip shows today's contributions against the daily limit.
- Signed out: analysis works fully, and a note under the upload area invites people to sign in to contribute. The Dataset tab and the contribute checkbox stay hidden.
- Signed in: "Add this photo…" is ticked by default. During stage 7 the status reads "saving to dataset…". The photo goes up downscaled (≤ 2048 px, re-encoded, so no location data). If the upload fails, analysis still completes, with a warning in the field notes.
- Dataset tab: everyone signed in sees stats and the gallery. **Accept/Reject appear only for reviewers.** Thumbnails come from 10-minute signed links, so a page left open will eventually show broken images until it is refreshed. A future design could refresh links on demand.
- Privacy copy for cloud mode: "Analysis runs in your browser. Contributed photos are re-encoded without location or camera data and stored privately; nothing is used for training until a reviewer accepts it."
- Design ideas not built: a reviewer queue (filter "unreviewed" with keyboard accept/reject), contributor profile pages, and showing each tile's contributor display name (it currently stores only the Clerk user ID).

## 11. Change log

- **2026-11-20**: Inference API, dashboard data export and data format created (`predict.py`, `serve.py`, `export_dashboard_data.py`).
- **2026-11-21**: ONNX bundle (`export_onnx.py`, `onnx_predict.py`) checked against PyTorch: 99.9996% label agreement at the same resolution, ≥99.65% against full-resolution evaluation, coral cover within 0.0001. Responses now include `runtime` (`pytorch` / `onnxruntime`). Deployment options for Vercel added (section 2).
- **2026-11-21**: Training became resumable and gained an optional poly LR schedule. Curves add `learning_rate_end`. Smoke-test runs (`smoke-*`) never appear in the export. Expect new runs whose numbers replace those in section 4.
- **2026-11-21**: Optional rare-class weighting added. Run config adds `lr`, `lr_schedule`, `warmup_steps`, `class_weights` and `class_weight_max`. Corrected the zero-IoU list: 9 categories score zero, and 2 (seagrass, turbinaria) are unmeasurable on validation.
- **2026-11-23**: Local dashboard (Analyze / Models / Dataset), contribution store and `promote.py` added. New endpoints `/production` and `/contributions/*`. Runs carry a `complete` flag. ModelInfo carries `tta`. See sections 7–8.
- **2026-11-23**: Mask editor, `POST /contributions/{id}/label`, `label_source` on contributions, `by_label_source` in stats. Training can now consume reviewed contributions (`--extra-train`), with Coralscapes duplicates excluded.
- **2026-11-25**: Static Vercel build with in-browser inference (`build_web.py`, `browser-inference.js`); config-driven `api`/`browser` modes in `app.js`.
- **2026-11-26**: Production model promoted (weighted poly run + TTA). Section 4 numbers updated. Per-category chart shows categories absent from validation as "not in val.". The Vercel build uses the production bundle (browser agreement with Python 98.3%, about 4.5 s per photo with TTA).
- **2026-11-27**: Field-guide redesign implemented, with a Home page, the live 7-stage Analyze pipeline and annotated field notes. Release criteria were changed at the owner's request (precision ≥ 70%, one-sided generalisation check), and the production model is now approved (6/6 checks). `/predict` returns `images.labels`.
- **2026-11-27**: Cloud mode added: Clerk sign-in, Supabase storage, `/api` FastAPI function, contributor and reviewer roles, cloud training export.
