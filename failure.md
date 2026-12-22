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

- **Update 2026-11-23:** A 32×32-thumbnail near-duplicate check over all 2,075 images found no cross-split near duplicates (threshold 6, mean absolute difference). It found one within-train near-duplicate pair (train:502/train:547, 4.58) besides the known test pair. The same index now keeps dashboard contributions that duplicate any Coralscapes image out of training exports.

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


### F07 supporting evidence ? ordering audit, 2026-09-23

The current 64-image-buffer reconstruction leaves 48.88% same-site adjacency and a final 128-image segment that is 96.80% site9 on average across ten epochs. A global-permutation proposal reduces adjacency to 6.93%, with every training image still present exactly once. Results: `rebuild/artifacts/ordering-audit/summary.md`. This establishes uneven site mixing, not that it caused the model-quality failure. No shuffling fix has been implemented or tested for accuracy; F07 remains open with no final verified solution.

### F07 supporting evidence - isolated loader verification

The proposed global loader passed all-pair source-byte/decode checks, ten-epoch permutation checks, and 16 seeded augmentation parity checks; project tests total 15 passing. Report: `rebuild/artifacts/global-loader-verification-20260923-142916/summary.md`. Active training still uses the existing buffer loader. This is verified data plumbing, not a verified model-quality solution; F07 remains open. Additional disposable cache storage is 4.28 GB.


## F08 - GPU integration check incorrectly rejected AMP scale calibration

- **Status:** Resolved in the diagnostic; no change to the training scaler policy.
- **Problem:** The initial smoke check assumed gradients must be finite on the first mixed-precision attempt. The default scale overflowed, causing the check to fail despite scaler skip/reduction behavior.
- **Final verified solution:** Check that an overflow attempt reduces the scale without changing the output-head weights, then require a finite gradient/parameter update within a bounded retry count. Keep true nonfinite-parameter or failure-to-recover errors fatal. Training separately records AMP skips and rejects epochs with no optimizer updates.
- **Verification:** The GPU integration check recovered after one skipped attempt for batch size two and two for batch size one, then completed finite updates, evaluation, and state reload. Report: `rebuild/artifacts/global-training-check-20260923-144030/report.json`. All 18 project tests passed.
- **Scope:** This fixes an overly strict verification assertion, not model accuracy. Global mode is now an optional training integration, but its ten-epoch model-quality experiment has not been run; F07 remains unresolved.


### F07 update - global-shuffle training, 2026-09-24

Run 20260924-044104 completes the previously pending global-loader experiment. Its best checkpoint is epoch 10: validation mean IoU 15.93%, coral precision 83.21%, recall 58.91%, and labeled-pixel accuracy 68.00%; 24/39 categories have positive IoU. The buffer ten-epoch baseline was 10.32%, 78.85%, 45.56%, and 63.80%, with 16 positive categories. All ten saved training orders and hashes were verified, and best-checkpoint metadata matches the history.

This improves measured coverage but does not resolve F07: about 41.09% of annotated coral pixels remain missed, 16.79% of predicted coral pixels are non-coral, and branching-alive IoU regressed from 2.91% to 0.28%. Meandering-dead IoU fell from 0.44% to zero. Matching prediction-image review is pending. The experiment also changes augmentation RNG assignment, so the causal contribution of ordering alone is not isolated. No final verified solution is recorded. Earlier statements that the global experiment was unrun describe historical status and are superseded by this update.

The run recorded seven AMP skips overall and zero in epoch 10; occasional skips with subsequent successful training do not reopen the resolved smoke-test assertion issue F08. No training policy change was made during this review.


### F07 visual review completed - 2026-09-24

Compared global ten-epoch sheets with the buffer baseline. Validation:2 has fewer conspicuous extra coral regions (predicted area 5.49% to 2.39%, target 1.66%), but validation:0 undercoverage worsens (3.07% to 1.22%, target 7.87%) and validation:1 still predicts no coral. Training:0 labels the central anemone as coral; training:2 still overpredicts coral. Better aggregate validation metrics do not resolve these specific failures. Area comparisons are not overlap scores.

Full-validation branching-alive targets increasingly map to other coral types: global predictions assign 25.86% to acropora alive, 12.08% to other coral alive, and 9.98% to table acropora alive; 30.14% still become hard substrate. This substantiates subtype confusion despite better grouped coral metrics. The final verified solution remains none. A same-settings, fresh 20-epoch global duration experiment is recommended but unrun; no new training remedy is marked successful.


### F07 update - completed global 20-epoch experiment

Run 20260924-073711 selects epoch 19: mean IoU 17.63%, coral precision 82.12%, recall 56.31%. This improves class-averaged overlap over global ten epochs (15.93%) but reduces grouped recall (58.91% previously). Branching-alive IoU improves from 0.28% to 7.21%; rubble regresses from 32.12% to 18.49%, branching dead from 13.37% to 6.65%. Anemone and meandering dead remain at zero IoU. Epoch 20 has higher recall 73.87% but lower precision 76.13% and mean IoU 16.64%; it is not the selected best.pt. Matching epoch-19 image review is pending. Longer training has not resolved the overall quality failure; final verified solution remains none. No further training change is recorded as a fix.


### F07 epoch-19 visual review and efficiency assessment

Visual review is complete. Training anemone is partially recovered, but validation anemone IoU remains zero. Validation:0 introduces a large false table-acropora-dead region despite a closer total coral area; validation:1 still misses its small coral patch. Full-validation rubble-to-hard-substrate confusion increases from 22.44% to 48.76% of annotated rubble pixels. Final verified model-quality solution remains none. Proposed continuation/profiling/report automation concerns experiment efficiency, not a verified repair of these errors.

### F07 candidate remedies implemented, not yet verified - 2026-11-21

Two optional training changes now exist: a poly LR schedule with warm-up (`--lr-schedule poly`) and inverse-sqrt class weighting (`--class-weights inv-sqrt`). Both are tested for correct mechanics only. A 20-epoch global poly run started 2026-11-21 (`artifacts/20261121-011001`). No model-quality effect is established; neither is recorded as a solution. Correction to earlier summaries: seagrass and turbinaria have no validation pixels, so their IoU is undefined rather than zero. In the epoch-19 model, 9 classes with validation pixels have zero IoU.

### F07 update - poly schedule, class weighting and production promotion (2026-11-26)

Poly LR (run 20261121-011001) raised the best validation mean IoU from 17.63% to 21.16%, and coral recall from 56.31% to 71.68%. Adding inverse-sqrt class weights (20261125-111418) reached 23.38% (24.04% with flip TTA), recall 77.04% and 34/39 positive categories. Coral precision fell to 72.5–72.9%. On the official test split, evaluated once, the selected model scored 33.76% mean IoU with all 39 categories above zero.

On validation, trash, other animal, sea urchin and dead clam still score zero. Seagrass and turbinaria are absent from validation, so any prediction of them scores 0 there.

The model is served as production but fails 2 of 6 local release checks: coral precision below 75%, and a two-sided validation–test gap of 9.7 points, where test is higher. **Final verified solution: none yet.** Coverage and overlap improved substantially, but precision fell, rare categories remain weak, and performance on unfamiliar photographs is unmeasured. Visual review of the new model's prediction sheets has not been done.

## F09 - Training state cannot be resumed from current checkpoints

- **Status:** Resolved for new runs (2026-11-21). Runs before this date cannot be resumed exactly.
- **Problem:** train.py saved model state and inference/evaluation metadata, but omits optimizer, AMP scaler, and RNG state. Longer experiments repeat earlier epochs, and the final model is lost when it is not the best checkpoint.
- **Evidence:** Inspected checkpoint-writing code; 20-epoch experiment started fresh and repeated the first ten epochs (matching recorded mean-IoU values). About 47-48 minutes of work could have been avoided with a suitable continuation checkpoint.
- **Final verified solution:** Each full-training epoch atomically writes `last.pt`: model, AdamW, AMP scaler, LR scheduler, Python/NumPy/torch/CUDA RNG state, completed epochs, best score, history, configuration and data-order provenance. `train.py --resume last.pt` restores all of it and continues in the same folder. A constant-LR run may be extended with a larger `--epochs`; a poly-schedule run must keep its original epochs. Resume refuses mismatched data-order provenance.
- **Verification:** `rebuild/test_resume.py`. A CPU run interrupted during epoch-2 validation and then resumed is bit-identical to an uninterrupted 3-epoch poly run (weights, best.pt, history, LR). A 2-epoch constant run extended to 3 equals a direct 3-epoch run. Removing the RNG, optimizer or scheduler restore each makes the test fail. On the GPU with real data, a smoke run resumed from epoch 1 matched an uninterrupted 2-epoch smoke run in losses, AMP skips (1, 2), mean IoU and final AMP scale (8192). The disposable smoke artifacts were deleted. Bitwise GPU determinism is still not claimed (F06).
- **Scope:** Old checkpoints remain non-resumable; loading their weights into a fresh optimizer is fine-tuning, not exact resume. This fixes workflow efficiency, not model quality (F07).
