# CoralSpotter failure register

Record confirmed major problems here as they arise. For each resolved problem, retain only the final adopted solution and evidence that it worked. Do not list speculative fixes or failed attempts as solutions. Keep unresolved problems open with **Final verified solution: none yet**. Diagnostic plans and experiments belong in `teach.md` and `changes.md`. Do not mark a problem resolved merely because a command completed.

## F01 — Prototype was unsuitable as evidence of real-photo identification

- **Status:** Retired; replacement model quality remains open under F07.
- **Problem:** The prototype's metadata described 41 synthetic detection examples and 90 classification examples; its accuracy/species claims were not independently validated. Static inspection also reported incompatible inference interfaces and image-processing/model-loading issues. These old runtime issues were not reproduced as executed tests.
- **Final adopted solution:** Replace the active prototype path with an isolated real-data segmentation pipeline, remove unused prototype code and synthetic assets from the working tree, and replace unsupported README claims. Preserve original files in Git history (`efe039b`) and the historical README under `reference/`.
- **Verification:** Real-data audit passed; active pipeline tests and checkpoint loading passed after legacy removal. This verifies the replacement workflow, not reliable coral identification.

## F02 — Restricted network blocked dataset metadata download

- **Status:** Resolved.
- **Problem:** The initial metadata request failed with a connection error in the restricted environment.
- **Final verified solution:** Use approved network access and the pinned, resumable core-dataset downloader.
- **Verification:** All 16 core files downloaded; all 13 data shards passed upstream SHA-256 and size checks. Provenance: `rebuild/download-manifest.json`.

## F03 — Tiny-learning report failed JSON serialization

- **Status:** Resolved.
- **Problem:** Training finished, but a NumPy boolean in the gate result could not be serialized by `json.dumps`.
- **Final verified solution:** Convert the gate expression to a native Python `bool` before writing the report.
- **Verification:** A complete rerun wrote `rebuild/tiny-report.json` with `passed: true`, crop mean IoU approximately 0.7409, and falling loss. This is a tiny-subset check only.

## F04 ? Model predicts no coral after one epoch

- **Status:** Resolved for the zero-prediction symptom; identification quality is tracked separately in F07.
- **Problem:** Run `20260922-001956` predicted zero coral pixels across scored validation pixels, giving zero coral recall and undefined precision.
- **Final verified solution:** Train the same architecture and learning configuration for five epochs from pretrained initialization, as completed in `20260922-010918`. No class-weighting or inference-scale change was needed to remove this symptom.
- **Verification:** Full-validation coral predictions appeared at epoch 3. Epoch 5 reached coral precision 0.706596 and recall 0.302434, with mean IoU 0.077932. Inspection of the user's new training and validation sheets confirmed actual coral regions are now predicted, including recovered large massive/meandering regions in training examples 2 and 3.
- **Scope:** This resolves absence of all coral predictions, not reliable identification. It demonstrates longer training helped in this configuration, not that duration explains every remaining error. See F07.

## F05 — Duplicate image within the official test split

- **Status:** Known data limitation; not corrected.
- **Problem:** Exact decoded-image hashes match for `test:254` and `test:256`. No exact duplicate or dive-site leakage was found between splits.
- **Final verified solution:** None; retaining the official split and disclosing duplication is a reporting decision, not a repair of the source dataset. Any future deduplicated test analysis must be separately labeled.
- **Evidence:** `rebuild/audit-report.json`.

## F06 — GPU loss is not strictly deterministic

- **Status:** Known reproducibility limitation; not corrected.
- **Problem:** PyTorch warns that the CUDA cross-entropy implementation used here is not deterministic. With `warn_only=True`, training continues.
- **Final verified solution:** None for bitwise determinism. Record seeds, dependency versions, configuration, and this limitation; do not claim exact repeatability from those records alone.
- **Evidence:** Warning emitted during tiny training and the one-epoch rehearsal. The warning itself does not establish the cause of zero coral recall.


## F07 ? Coral misses, false positives, and weak category identification

- **Status:** Open.
- **Problem:** The five-epoch model still misses about 69.76% of labeled validation coral pixels; about 29.34% of its predicted coral pixels are non-coral. Only 12 of 39 categories have positive validation IoU, and many coral categories remain unrecognized. Grouped coral correctness does not require the correct coral subtype.
- **Visual evidence:** In the five-epoch prediction review, validation:0 predicts coral over 18.45% of scored pixels versus 7.87% annotated, and validation:2 predicts 7.82% versus 1.66% annotated. Their masks visibly contain extra coral regions. Validation:1 and validation:3 predict no coral despite small annotated coral regions. Predicted and annotated area fractions alone are not precision or recall.
- **Latest evidence:** Ten-epoch run `20260922-014459` improves validation mean IoU to 0.103201, coral precision to 0.788451, and recall to 0.455637, with 16/39 categories having positive IoU. It still misses about 54.44% of labeled coral and many categories remain unrecognized. Class gains are uneven; table acropora alive IoU fell from about 11.88% to 9.87%. Ten-epoch visual review completed on 2026-09-23: conspicuous false positives in validation:0 decreased, but small coral remains missed and subtype errors persist. Labeled-pixel accuracy is 63.80%, which does not establish reliable coral-type identification. Exposure/confusion analysis confirms several weak classes were present in training, including algae-covered substrate (6.75% exposure; 89.3% of its validation pixels assigned to hard substrate).
- **Final verified solution:** None yet.
- **Closure evidence required:** Improved full-validation coverage and per-class overlap without unacceptable false positives, matching visual review, and explicit release criteria. Performance on unfamiliar photographs and a final frozen test evaluation remain unmeasured.
- **Reference artifacts:** `rebuild/artifacts/20260922-010918/history.json` and `prediction-review/`.
