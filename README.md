# CoralSpotter

An educational coral segmentation project undergoing a model-first rebuild.

The real Coralscapes dataset has been downloaded at a pinned revision and structurally audited. See [the rebuild runbook](rebuild/README.md) and [measured audit results](rebuild/audit-report.json).

The unused Streamlit app, synthetic examples, detector, classifier, and their dependency files have been removed from the working tree. Their original versions remain in Git history at commit `efe039b`. Historical accuracy and species-identification claims in the [preserved prototype README](reference/README.prototype.md) are unverified and do not describe the rebuild. The active dependencies are listed under `rebuild/requirements-*.txt`.

The new pipeline predicts 39 dataset categories, including coral growth forms, genera, visible conditions, and surrounding objects. It does not promise exact species identification or reliable predictions for every image type.

## Current status (2026-11-26)

- **Production model:** run `20261125-111418`, epoch 20 (DeepLabV3-MobileNetV3; global shuffle, poly LR, inverse-sqrt class weights; flip test-time augmentation), served as ONNX.
  - Validation mean IoU **24.0%**, coral precision 72.9%, coral recall 77.0%.
  - Official test split, evaluated once: mean IoU **33.8%**, coral precision 70.1%, coral recall 80.9%.
  - It passes all 6 local release checks, so it is marked **release-approved** for the showcase (see `rebuild/production/production.json` and `rebuild/release-criteria.json`).
- **Dashboard (field-guide design):** `python rebuild/serve.py`, then http://127.0.0.1:8000/. It has four pages:
  - **Home** explains the project.
  - **Analyze** shows each pipeline stage live, from the photo to an annotated image with numbered, explained regions.
  - **Models** shows how the production model was chosen.
  - **Dataset** grows a reviewed dataset with feedback and mask corrections.
- **Vercel build:** `python rebuild/build_web.py`. It is the same dashboard, and the model runs in the visitor's browser. With `--cloud`, signed-in users (Clerk) can contribute photos to a hosted dataset (Supabase) and reviewers can accept or reject them. The setup guide is [rebuild/cloud/README.md](rebuild/cloud/README.md). Not deployed yet.
- Quality is still limited: this is a showcase and learning project, not a field-validated survey tool. See [failure.md](failure.md) (F07).

Start with the [runbook](rebuild/README.md), the [dashboard data contract](rebuild/DASHBOARD_DATA.md) and the [design notes](DESIGN_NOTES.md).
