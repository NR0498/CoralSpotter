# CoralSpotter

An educational coral segmentation project undergoing a model-first rebuild.

The real Coralscapes dataset has been downloaded at a pinned revision and structurally audited. See [the rebuild runbook](rebuild/README.md) and [measured audit results](rebuild/audit-report.json).

The unused Streamlit app, synthetic examples, detector, classifier, and their dependency files have been removed from the working tree. Their original versions remain in Git history at commit `efe039b`. Historical accuracy and species-identification claims in the [preserved prototype README](reference/README.prototype.md) are unverified and do not describe the rebuild. The active dependencies are listed under `rebuild/requirements-*.txt`.

The new pipeline predicts 39 dataset categories, including coral growth forms, genera, visible conditions, and surrounding objects. It does not promise exact species identification or reliable predictions for every image type.

Model evaluation precedes frontend design and deployment. No production-ready trained model or deployed workflow is available yet.
