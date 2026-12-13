# 🌿 AgriCare AI

**An explainable deep-learning and MLOps platform for plant disease detection and farmer assistance.**

A farmer photographs a leaf; the system predicts the plant and disease, shows **where in the image the model looked** (Grad-CAM), and explains the result in simple **French, Arabic or English**. Uncertain results are never presented as a diagnosis: they are routed to an agronomist, and the feedback loop feeds the next model version.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=black)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)

> ⚠️ **AgriCare AI is a decision-support tool, not a replacement for an agronomist.** Results are indicative. Confirm a suspected disease with a specialist before applying any treatment. The app never generates pesticide recommendations.

---

## 📖 Table of contents
1. [Features](#-features)
2. [System architecture](#-system-architecture)
3. [Results](#-results)
4. [Tech stack](#-tech-stack)
5. [Project structure](#-project-structure)
6. [Getting started](#-getting-started)
7. [Using the app](#-using-the-app)
8. [API reference](#-api-reference)
9. [MLOps](#-mlops)
10. [Configuration](#-configuration)
11. [Testing](#-testing)
12. [Docker](#-docker)
13. [Limitations and responsible use](#-limitations-and-responsible-use)
14. [Roadmap](#-roadmap)
15. [Authors, data and references](#-authors-data-and-references)

---

## ✨ Features

**For the farmer (React web app, mobile-first)**
- Take a photo with the phone camera, choose one from the gallery, or drag-and-drop / paste on a computer.
- Predicted plant and disease with a **confidence ring**.
- **Grad-CAM slider**: drag to compare the original photo with the heatmap of the regions that influenced the prediction.
- Plain-language explanation: what it means, what to look for, what can be done.
- **French / Arabic (right-to-left) / English** interface.
- "Was this result correct?" feedback, and a local history of the last scans (stored only on the device).

**Safeguards (reliability first)**
- **Photo quality gates**: blurry, too dark, overexposed, too small or "not a leaf" images are rejected with a reason in the user's language.
- **Confidence policy**: normal result ≥ 0.80, cautious result between 0.50 and 0.80, **no diagnosis at all** below 0.50 (`unknown`).
- Every result carries a disclaimer; advice text comes from a curated knowledge base, never from a language model.

**ML engineering**
- Custom CNN baseline vs **ResNet18** vs **MobileNetV3-Small** (transfer learning, two-phase fine-tuning).
- Metrics beyond accuracy: macro precision / recall / F1, confusion matrix, parameters, training time.
- Data validation (corrupt files, duplicates, leakage check), parameter validation, reproducible DVC pipeline.
- MLflow experiment tracking and model registry (`production` / `challenger` aliases).
- Monitoring: drift report (PSI + KS, optional EvidentlyAI), Plotly dashboard, prediction logging.
- Human-in-the-loop: Streamlit expert review queue, farmer feedback API, champion / challenger retraining with a manual promotion step and rollback.

---

## 🏗️ System architecture

```mermaid
flowchart LR
    A["PlantVillage dataset"] --> B["Validate and split (DVC stages)"]
    B --> C["Train in Colab: ResNet18 / MobileNetV3"]
    C --> D[("MLflow runs and registry")]
    C --> E["best.pt"]
    E --> F["FastAPI backend"]
    F --> G["React app: photo, prediction, Grad-CAM"]
    F -->|"uncertain photos"| H["Review queue"]
    G -->|"farmer feedback"| I[("Feedback store")]
    H --> J["Streamlit review app (agronomist)"]
    J --> I
    F --> K["Prediction log"]
    K --> L["Drift report and dashboard"]
    I --> M["Weekly Airflow DAG"]
    L --> M
    M --> N["Retrain challenger"]
    N --> O{"Beats the champion?"}
    O -->|"yes"| P["Promote and roll out"]
    O -->|"no"| Q["Keep the champion"]
    P --> E
```

A longer description of each MLOps step is in [`docs/MLOPS.md`](docs/MLOPS.md).

---

## 📊 Results

Test-set results of the first training run on the PlantVillage benchmark (random 70/15/15 split, ~54k images, 38 classes):

| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Parameters | Training time |
|---|---:|---:|---:|---:|---:|---:|
| Custom CNN (from scratch) | 99.26 % | 99.16 % | 98.89 % | 99.01 % | 1.18 M | 57.6 min |
| **ResNet18 (transfer learning)** | **99.42 %** | 98.96 % | 99.19 % | **99.06 %** | 11.2 M | 33.7 min |
| MobileNetV3-Small (transfer learning) | _fill in after running the notebook_ | | | | 1.5 M | |

> **Read these numbers with care.** PlantVillage contains clean laboratory photos, and several photos of the same leaf can end up in both the training and the test set. Scores around 99 % on this benchmark do **not** predict accuracy on real field photos. The notebook therefore also measures near-duplicate leakage, re-trains on a leakage-free *group split*, and lets you test your own phone photos. Add the group-split and field-photo results here once you have them.

---

## 🛠️ Tech stack

| Area | Technology |
|---|---|
| Deep learning | PyTorch, torchvision (ResNet18, MobileNetV3-Small, custom CNN) |
| Explainability | Grad-CAM |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React 18, Vite (plain CSS, no UI framework) |
| Experiment tracking & registry | MLflow |
| Data versioning & pipeline | DVC |
| Monitoring | PSI / KS drift tests, EvidentlyAI (optional), Plotly |
| Human review | Streamlit |
| Orchestration | Apache Airflow (weekly DAG) |
| Packaging & tests | Docker, pytest |

---

## 📂 Project structure

```text
AgriCare-AI/
├── params.yaml                  # all hyper-parameters and thresholds (validated at start-up)
├── dvc.yaml                     # validate -> split -> train -> evaluate -> reference -> monitor
├── review_app.py                # Streamlit expert review queue
├── backend/app/main.py          # FastAPI: /health /classes /predict /feedback /monitoring/summary
├── frontend/                    # React + Vite app (fr / ar / en, RTL, camera, Grad-CAM slider)
│   └── src/components/          # Home, Preview, Loading, Result, Feedback, CompareSlider, Gauge, ...
├── src/agricare/
│   ├── config.py                # params loading and validation
│   ├── data/                    # validate.py, split.py, dataset.py
│   ├── models.py                # CNN, ResNet18, MobileNetV3-Small
│   ├── train.py  evaluate.py  compare.py  register_model.py
│   ├── explain/gradcam.py       # Grad-CAM + heatmap overlay
│   ├── inference/               # predictor, image quality gates, curated knowledge, labels
│   └── mlops/                   # store, tracking, drift, dashboard, reference,
│                                #   retrain, promote, import_colab
├── knowledge/diseases.json      # curated farmer text (fr / ar / en) - to be verified by an agronomist
├── airflow/dags/                # weekly monitoring + retraining DAG
├── notebooks/                   # Colab notebooks used for training
├── scripts/                     # install_model.py, setup_dvc.sh, calibrate_thresholds.py
├── tests/                       # pytest suite (API, models, validation, MLOps loop)
├── docs/                        # MLOPS.md, DEFENSE.md
├── Dockerfile  docker-compose.yml
└── requirements.txt  requirements-mlops.txt  requirements-serve.txt
```

The dataset, the trained weights, the MLflow database and any user photos are **not** stored in this repository (see [Getting started](#-getting-started)).

---

## 🚀 Getting started

### Prerequisites
- Python 3.10 – 3.12 (very new versions such as 3.14 may lack wheels for some packages)
- Node.js 18+
- A Google account for training on Colab (a free T4 GPU is enough)

### 1. Clone and install

```bash
git clone https://github.com/Mouhamed-Aziz-Mejri/AgriCare-AI.git
cd AgriCare-AI

python -m venv .venv
# Windows (cmd):         .venv\Scripts\activate
# Windows (PowerShell):  .venv\Scripts\Activate.ps1
# macOS / Linux:         source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
pip install -r requirements-mlops.txt        # monitoring, dashboard, review app (optional)

cd frontend
cp .env.example .env                         # Windows cmd: copy .env.example .env
npm install
cd ..
```

### 2. Get the dataset
Download **`Plant_leaf_diseases_dataset_without_augmentation.zip`** from Mendeley Data (DOI [10.17632/tywbtsjrjv.1](https://data.mendeley.com/datasets/tywbtsjrjv/1)). Use the *without augmentation* version: augmentation is applied inside the training pipeline, which avoids leakage. Training happens in Colab, so you only need the data locally if you want to run training, evaluation or the monitoring reference on your own machine.

### 3. Train the models (Google Colab)
Open the notebook in [`notebooks/`](notebooks/) in Colab, choose **Runtime → Change runtime type → T4 GPU**, and run the cells from top to bottom. It downloads the data, trains the models, evaluates them, checks for leakage and downloads `agricare_models.zip`. Training progress is saved to Google Drive, so a disconnection resumes from the last epoch.

### 4. Install the trained model into the project

```bash
python scripts/install_model.py "path/to/agricare_models.zip" --model resnet18
# or: --model mobilenet_v3_small
```
This copies `best.pt` to `checkpoints/<model>/`, verifies it loads, and points `params.yaml` at it.

### 5. Run the application

```bash
# Terminal 1 - API  (http://127.0.0.1:8000/docs)
uvicorn backend.app.main:app --reload --host 0.0.0.0

# Terminal 2 - web app  (http://localhost:5173)
cd frontend
npm run dev
```
In VS Code you can instead run **Tasks → Run Task → Run app (API + Frontend)**.

**Testing on a phone:** connect it to the same Wi-Fi, set `VITE_API_URL=http://<your-PC-IP>:8000` in `frontend/.env`, start the API with `AGRICARE_CORS="*"`, and open `http://<your-PC-IP>:5173`.

---

## 📱 Using the app

1. Choose **Take a photo** or **Choose from gallery** (or drop / paste an image on a computer).
2. Press **Analyse the leaf**.
3. Read the verdict, drag the slider to see what the model looked at, and read the advice.
4. Tell the app whether the result was correct. Your feedback helps improve the model.

| Result status | Meaning |
|---|---|
| `ok` | Confident prediction (≥ 0.80) |
| `low_confidence` | Prediction shown with a caution banner (0.50 – 0.80) |
| `unknown` | No diagnosis shown (< 0.50): possibly an unsupported plant or disease |
| `invalid_image` | Photo rejected before analysis (blurry, dark, too small, not a leaf) |

---

## 🔌 API reference

Interactive documentation: `http://127.0.0.1:8000/docs`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Model name, number of classes, device |
| `GET` | `/classes` | Supported plant / condition classes |
| `POST` | `/predict?lang=fr\|ar\|en` | Multipart image upload. Returns `status`, prediction, top-3, curated advice, quality checks and Grad-CAM images (base64). Optional `repeat_of=<prediction_id>` re-requests the same photo (e.g. language switch) without logging it again |
| `POST` | `/feedback` | Form fields `prediction_id`, `verdict` (`correct` / `incorrect`), optional `correct_class`, optional `file` (photo, sent only with consent) |
| `GET` | `/monitoring/summary` | Counts, uncertain rate, latency percentiles, feedback accuracy |

```bash
curl -F "file=@leaf.jpg" "http://127.0.0.1:8000/predict?lang=en"
```

---

## 🔁 MLOps

| Step | Command |
|---|---|
| Data validation and split | `python -m agricare.data.validate` then `python -m agricare.data.split` |
| Whole pipeline (DVC) | `bash scripts/setup_dvc.sh` once, then `dvc repro` |
| Put Colab runs into MLflow | `python -m agricare.mlops.import_colab "agricare_models.zip" --register` |
| Browse experiments | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Monitoring baseline | `python -m agricare.mlops.reference` |
| Drift report | `python -m agricare.mlops.drift` → `reports/drift_report.html` |
| Dashboard | `python -m agricare.mlops.dashboard` → `reports/dashboard.html` |
| Expert review queue | `streamlit run review_app.py` |
| Retrain on feedback | `python -m agricare.mlops.retrain --model resnet18` |
| Promote the challenger | `python -m agricare.mlops.promote` |
| Weekly automation | `airflow/dags/agricare_mlops_dag.py` |

How the retraining loop protects model quality:
- It refuses to run until enough labelled photos exist (`retrain.min_feedback`).
- Feedback is mixed with replayed original training images to avoid forgetting.
- The challenger must not lose more than `promote_tolerance` macro-F1 on the original test split **and** must not be worse on a holdout of the feedback photos.
- An agronomist's label always overrides a farmer's label for the same photo.
- Promotion is manual by default; the previous model is kept as `best_prev_<time>.pt` for rollback.

> To version the dataset with DVC, first delete the "LARGE FILES" block in `.gitignore` (DVC cannot track paths that Git ignores).

---

## ⚙️ Configuration

Everything lives in [`params.yaml`](params.yaml) and is validated at start-up.

| Section | Examples |
|---|---|
| `data` | image size, split ratios, excluded classes |
| `models` | epochs, learning rates, layers to fine-tune |
| `inference` | checkpoint to serve, image-quality thresholds, confidence thresholds, upload limit |
| `monitoring` | PSI alert level, minimum production rows, reference file |
| `retrain` | minimum feedback, replay ratio, promotion tolerance |

Environment variables: `AGRICARE_CHECKPOINT` (model file), `AGRICARE_PARAMS` (params file), `AGRICARE_CORS` (allowed web origins), `VITE_API_URL` (frontend → API address).

---

## 🧪 Testing

```bash
pytest -q
```
The suite covers image-quality validation, the knowledge base, checkpoint loading and Grad-CAM for each model type, the prediction and feedback API (including invalid requests), the review queue, drift detection and the dashboard. Tests run in an isolated temporary folder and need no dataset or trained weights.

---

## 🐳 Docker

```bash
docker compose up --build        # web app on http://localhost:8080, API on http://localhost:8000
```
Requires `checkpoints/resnet18/best.pt` on the host (it is mounted into the API container). The Docker files are provided but have not been verified in a full build yet.

---

## ⚠️ Limitations and responsible use

- **Lab images:** PlantVillage photos are clean and uniform. Field performance will be lower, and the drift report is expected to raise alerts on real photos.
- **Possible leakage:** near-duplicate photos of the same leaf can inflate benchmark scores. Report the group-split score as well.
- **Scope:** only the 14 species / 38 classes of the dataset are supported; other plants should end as `unknown`.
- **Confidence is not correctness:** softmax scores are not calibrated; thresholds were set by hand and should be recalibrated with real photos (`scripts/calibrate_thresholds.py`).
- **Advice text:** the knowledge base is generic until reviewed by an agronomist using verified Tunisian sources. No chemical treatments are generated.
- **Privacy:** photos are stored only when a result was uncertain or the user sends feedback (a consent notice is shown). Never publish `data/feedback/` or `data/review_queue/`.
- **Feedback quality:** farmer feedback can be wrong; only expert labels are fully trusted.
- **Validation status:** the MLOps loop, API and UI were validated on a small synthetic dataset plus the automated tests. Real-traffic behaviour has not been measured yet.

---

## 🗺️ Roadmap

- [ ] Collect real field photos from Tunisian farms and rebuild the drift reference from them
- [ ] Add an explicit "not a leaf / background" class or an out-of-distribution detector
- [ ] Calibrate confidence scores (temperature scaling)
- [ ] Agronomist-verified advice for every class, including local crops (olive, citrus, date palm)
- [ ] On-device model (ONNX / TFLite) for offline use
- [ ] Verified Docker deployment and public demo

---

## 👥 Authors, data and references

**Authors:** Mouhamed Aziz Mejri and Aziz Trabelsi — academic project, 2025–2026.

**Data:** J. Arun Pandian and G. Geetharamani, *Data for: Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network*, Mendeley Data, 2019. DOI [10.17632/tywbtsjrjv.1](https://data.mendeley.com/datasets/tywbtsjrjv/1). Please check the dataset page for its license and citation requirements.

**References**
- D. P. Hughes and M. Salathé, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, 2015. <https://arxiv.org/abs/1511.08060>
- R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, 2017.
- MLflow — <https://mlflow.org/> · DVC — <https://dvc.org/>

**License:** no license file has been added yet. Add a `LICENSE` file (for example MIT) if you want others to reuse the code.