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

The audit found one exact duplicate pair within test (`test:254`, `test:256`). Official splits remain unchanged for reproducibility. This slightly repeats one image in aggregate test metrics; report the duplication whenever reporting those metrics. No exact duplicate leakage or shared site IDs was found between splits. Near duplicates have not been audited.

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
