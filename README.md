# CoralSpotter

**Label every pixel of an underwater reef photo across 39 categories — and watch how the model got its answer.**

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.20-005CED)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-Coralscapes%20(Apache--2.0)-2E7D6B)

CoralSpotter is an educational computer-vision project trained on real underwater survey photos from the [Coralscapes](https://huggingface.co/datasets/EPFL-ECEO/coralscapes) dataset. It highlights coral, algae, sand, fish, rubble, and survey tools in a clean field-guide web app—and stays honest about what it can and cannot identify.

> **Note:** This is a showcase and learning project, not a species identifier or a field-validated marine survey tool.

![CoralSpotter Home Page](docs/screenshots/home-hero.png)

---

## Highlights

- **39 underwater categories:** Groups living coral, bleached coral, dead coral, algae, seabed, fish, and survey gear using the official Coralscapes palette.
- **Step-by-step live analysis:** Shows all 7 steps from photo upload to annotated field notes, including timings, confidence heatmap, and region labels.
- **Lightweight deployment:** Runs on CPU via a 44 MB ONNX model (no PyTorch needed to serve) or directly in the browser with `onnxruntime-web`.
- **Reproducible training:** Uses a pinned dataset, automated data audit, resumable checkpoints, and a one-time test evaluation after validation selection.
- **Human-in-the-loop dataset:** Lets reviewers rate predictions, paint mask corrections, and export approved photos (checked for duplicates) for future training.

---

## The Problem & Solution

Manual labeling of underwater reef photos takes hours, while many demo apps use tiny synthetic datasets or hide model uncertainty.

CoralSpotter solves this with a clean, model-first workflow: train **DeepLabV3-MobileNetV3** on real Coralscapes survey photos, measure every experiment on the same validation split, show low-confidence warnings next to every prediction, and serve the final model as a small ONNX file that runs locally or in the browser.

---

## How It Works

```mermaid
flowchart LR
    A["Coralscapes Photos<br/>(2,075 images)"] --> B["Audit & Train<br/>(PyTorch)"]
    B --> C["Select on Validation<br/>+ 1x Test Check"]
    C --> D["Export ONNX<br/>(44 MB)"]
    D --> E["Dashboard & API<br/>(Local or Browser)"]
    E --> F["Feedback & Review<br/>(Optional Loop)"]
```

| Mode | Where the model runs | Status |
|---|---|---|
| **Local app (`serve.py`)** | Your machine (CPU ONNX or PyTorch) | **Working & verified** |
| **Static web build (`build_web.py`)** | Visitor's browser (`onnxruntime-web`) | **Built; not deployed** |
| **Cloud app (`build_web.py --cloud`)** | Browser inference + Clerk login + Supabase storage on Vercel | **Implemented & mock-tested; not deployed yet** |

---

## Screenshots & Demos

### Live 7-Step Analysis
Upload any reef photo and watch the app read, resize, normalize, run the model, estimate confidence, paint the mask, and add numbered field notes.

| Steps 1–2: Read & Resize | Steps 3–5: Normalize, Flip TTA & Confidence |
|---|---|
| ![Analyze Steps 1 and 2](docs/screenshots/analyze-top.png) | ![Analyze Steps 3 to 5](docs/screenshots/analyze-pipeline.png) |

### Step 7: Annotated Field Notes
Outlines, numbered markers, category descriptions, predicted coral cover, and an automatic warning when confidence is low.

![Annotated Field Notes Result](docs/screenshots/analyze-result.png)

### Models & Validation Results
Side-by-side comparison of all 7 training runs, release checks, learning curves, and per-category scores.

![Models and Training Runs](docs/screenshots/models.png)

### Field Guide & Growing Dataset

| 39 Categories | Contributed Photos & Review |
|---|---|
| ![39 Coralscapes Categories](docs/screenshots/home-categories.png) | ![Growing Dataset Page](docs/screenshots/dataset.png) |

### Real Dataset vs. Model Prediction
Validation photo (left), human annotation with black = ignored (middle), and production model prediction (right):

![Validation Prediction Comparison](docs/screenshots/validation-sheet.jpg)

---

## Results at a Glance

The promoted production model is run **`20261125-111418`** (DeepLabV3-MobileNetV3, epoch 20, global shuffle, poly learning rate, rare-class weighting, horizontal-flip TTA):

| Split | Images | Mean IoU | Coral Precision / Recall | Pixel Accuracy | Classes Found |
|---|---:|---:|---:|---:|---:|
| **Validation** *(used to choose model)* | 166 | **24.0%** | 72.9% / 77.0% | 67.4% | 33 / 39 |
| **Test** *(evaluated once)* | 392 | **33.8%** | 70.1% / 80.9% | 71.0% | 39 / 39 |

- **ONNX vs. PyTorch match:** `100.00%` label agreement (44.2 MB model).
- **Local showcase gate:** **6 / 6 checks passed** (`rebuild/release-criteria.json`).

**Good to know (limits):**
- Model quality is still improving (`failure.md`, F07): 4 categories present in validation still score `0`, and `seagrass` / `turbinaria` do not appear in validation.
- Test scores higher than validation mainly because the category mix differs between splits.
- Confidence scores are relative hints, not guaranteed accuracy.
- The official test split contains one exact duplicate pair (`test:254` / `test:256`).
- Works best on underwater survey photos; aquarium, surface, and heavily filtered images are out of scope.

---

## Tech Stack

- **ML & Data:** Python `3.10–3.12`, PyTorch `2.8`, Torchvision `0.23`, NumPy, Pillow, PyArrow
- **Deployment:** ONNX `1.17`, ONNX Runtime `1.20` (CPU & browser), FastAPI, Uvicorn
- **Frontend:** Vanilla HTML/CSS/JavaScript (no build step), Chart.js
- **Cloud (optional):** Vercel, Clerk (sign-in & roles), Supabase (Postgres & private image storage)
- **Testing:** `pytest` (19 test files, 67 test cases)

---

## Quick Start

### Prerequisites
- **Python 3.10–3.12**
- **Run the app only:** no GPU needed (~120 MB of packages).
- **Train models:** CUDA GPU recommended and ~6 GB free disk space for Coralscapes.

### 1. Run the Web Dashboard (Lightweight)

**Linux / macOS:**
```bash
python3.12 -m venv .venv-serve
source .venv-serve/bin/activate
python -m pip install -r rebuild/requirements-onnx.txt uvicorn==0.34.2
python rebuild/serve.py
```

**Windows (PowerShell):**
```powershell
py -3.10 -m venv .venv-serve
.venv-serve\Scripts\Activate.ps1
python -m pip install -r rebuild/requirements-onnx.txt uvicorn==0.34.2
python rebuild/serve.py
```

Open **http://127.0.0.1:8000/** (API docs at **http://127.0.0.1:8000/docs**).

### 2. Full Training Setup (Optional)

```bash
python -m venv .venv-model
# Activate the venv, then:
python -m pip install -r rebuild/requirements-data.lock.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r rebuild/requirements-serve.txt -r rebuild/requirements-export.txt
```

---

## Common Commands

```bash
# Analyze a single photo from the terminal (no PyTorch needed)
python rebuild/onnx_predict.py rebuild/production/model photo.jpg --output out/

# Download and check the Coralscapes dataset
python rebuild/download_dataset.py
python rebuild/audit_dataset.py

# Quick sanity check before full training
python rebuild/train.py --tiny --steps 100

# Train with the production settings
python rebuild/train.py --shuffle global --epochs 20 --batch-size 2 --crop 512 \
  --lr-schedule poly --warmup-steps 500 --class-weights inv-sqrt --seed 42

# Pick the best validation model, score test once, and export ONNX
python rebuild/promote.py --top 2

# Export accepted user contributions for future training
python rebuild/contributions.py export --output rebuild/data/contributed

# Build the static browser version for Vercel
python rebuild/build_web.py
```

*(Cloud deployment also supports `python rebuild/build_web.py --cloud` with your Clerk publishable key and ClerkJS script URL, plus the database schema in [`rebuild/cloud/schema.sql`](rebuild/cloud/schema.sql).)*

---

## Project Structure

```text
CoralSpotter/
├── README.md                  # This overview
├── DESIGN_NOTES.md            # UI design & wording guidelines
├── failure.md                 # Tracked issues & fixes (F01–F09)
├── docs/screenshots/          # Demo screenshots used in this README
├── reference/                 # Archived prototype notes (unused)
└── rebuild/
    ├── download_dataset.py    # Downloads pinned Coralscapes data
    ├── audit_dataset.py       # Checks splits, labels & duplicates
    ├── model.py, train.py     # Model & training pipeline
    ├── promote.py             # Model selection, test check & ONNX export
    ├── serve.py               # FastAPI server + dashboard
    ├── contributions.py       # Local dataset growth & mask corrections
    ├── build_web.py           # Static / cloud Vercel bundler
    ├── dashboard/             # Web UI (Home, Analyze, Models, Dataset)
    ├── cloud/                 # Optional Vercel + Clerk + Supabase backend
    ├── production/            # Promoted model metadata & release checks
    └── test_*.py              # 19 pytest test files (67 tests)
```

---

## Testing & Verification

```bash
# Run the test suite (with full training dependencies installed)
python -m pytest rebuild -q

# Quick checks
python -m pytest rebuild/test_data.py -q
python -m pytest rebuild/test_cloud.py rebuild/test_build_web.py -q
```

Verified locally:
- Dashboard pages (`Home`, `Analyze`, `Models`, `Dataset`) and API routes (`/health`, `/model`, `/production`, `/predict`, `/docs`) all work on `http://127.0.0.1:8000/`.
- Live CPU ONNX prediction completes in **~1 s** per photo.
- Cloud build (`build_web.py --cloud`) packages cleanly (`51` files, `50.2 MB`) with no secrets in frontend code.

---

## Project Status

- **Done:** Dataset audit, training pipeline, 7 completed runs, promoted ONNX model (`20261125-111418`), local web dashboard, local contribution & mask-editing store.
- **Built, not yet live:** Static browser site, Vercel + Clerk + Supabase cloud backend (tested with mocks, awaiting real accounts & deploy).
- **Still open / planned:** Stronger rare-class accuracy (`failure.md`, F07), visual review of the latest run, pipeline replay, dark mode, and keyboard shortcuts.

---

## Author, License & Acknowledgements

- **Author:** `NR0498` ([github.com/NR0498/CoralSpotter](https://github.com/NR0498/CoralSpotter))
- **License:** No `LICENSE` file is currently in this repository. Check with the author before reusing code.
- **Dataset (Apache-2.0):** Jonathan Sauder, Viktor Domazetoski, Guilhem Banc-Prandi, Gabriela Perna, Anders Meibom, and Devis Tuia. *The Coralscapes Dataset: Semantic Scene Understanding in Coral Reefs* (2025). https://arxiv.org/abs/2503.20000
- **README structure inspired by:** [banesullivan/README](https://github.com/banesullivan/README)
