# 🌿 AgriCare AI

**An explainable deep-learning and MLOps platform for plant disease detection and farmer assistance.**

A farmer photographs a leaf; the system predicts the plant and disease, shows **where in the image the model looked** (Grad-CAM), and explains the result in simple **French, Arabic or English**. Uncertain results are never presented as a diagnosis: they are routed to an agronomist, and the feedback loop feeds the next model version.

[![CI](https://github.com/Mouhamed-Aziz-Mejri/AgriCare-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Mouhamed-Aziz-Mejri/AgriCare-AI/actions/workflows/ci.yml)
[![CD](https://github.com/Mouhamed-Aziz-Mejri/AgriCare-AI/actions/workflows/cd.yml/badge.svg)](https://github.com/Mouhamed-Aziz-Mejri/AgriCare-AI/actions/workflows/cd.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=black)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white)
![Airflow](https://img.shields.io/badge/Airflow-017CEE?logo=apacheairflow&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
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
10. [Monitoring](#-monitoring)
11. [Orchestration and continuous training](#-orchestration-and-continuous-training)
12. [CI/CD](#-cicd)
13. [Configuration](#-configuration)
14. [Testing](#-testing)
15. [Docker](#-docker)
16. [Limitations and responsible use](#-limitations-and-responsible-use)
17. [Roadmap](#-roadmap)
18. [Authors, data and references](#-authors-data-and-references)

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
- **ResNet18** vs **MobileNetV3-Small** (transfer learning, two-phase fine-tuning). ResNet18 is the served model; MobileNetV3-Small is the lightweight alternative.
- Metrics beyond accuracy: macro precision / recall / F1, confusion matrix, parameters, training time.
- Data validation (corrupt files, duplicates, leakage check), parameter validation, reproducible DVC pipeline with data versioning.
- MLflow experiment tracking and model registry (`production` / `challenger` aliases).
- Monitoring at two levels: system metrics (Prometheus, Grafana) and model metrics (drift report with PSI + KS, Plotly dashboard, prediction logging).
- Human-in-the-loop: Streamlit expert review queue, farmer feedback API, champion / challenger retraining with a promotion gate and rollback.
- Orchestration with Airflow (retries, timeout, failure callback), CI and CD with GitHub Actions.

---

## 🏗️ System architecture

```mermaid
flowchart LR
    A["PlantVillage dataset"] -->|"DVC"| B["Validate and split (DVC stages)"]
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
    F -->|"/metrics"| R["Prometheus"] --> S["Grafana"]
    K --> L["Drift report and dashboard"]
    I --> M["Weekly Airflow DAG"]
    L --> M
    M --> N["Retrain challenger"]
    N --> O{"Beats the champion?"}
    O -->|"yes"| P["Promote and roll out"]
    O -->|"no"| Q["Keep the champion"]
    P --> E
    T["GitHub Actions: CI then CD"] -->|"images"| U[("ghcr.io")]
```

A longer description of each MLOps step is in [`docs/MLOPS.md`](docs/MLOPS.md).

---

## 📊 Results

Test-set results of the first training run on the PlantVillage benchmark (random 70/15/15 split, 8,143 test images, 38 classes), from `reports/*_metrics.json`:

| Model | Accuracy | Macro-P | Macro-R | Macro-F1 | Params | Role |
|---|---|---|---|---|---|---|
| resnet18 | 0.9942 | 0.9911 | 0.9930 | 0.9919 | 11,196,006 | Served in production |
| mobilenet_v3_small | 0.9883 | 0.9852 | 0.9844 | 0.9847 | 1,556,806 | Lightweight alternative |

ResNet18 leads by about 0.7 points of macro-F1; MobileNetV3-Small has about 7 times fewer parameters, which makes it the candidate for mobile or low-resource deployment. Regenerate the table with `python -m agricare.compare` (`reports/model_comparison.md`). Training time is not shown: both models were trained on Colab and the time was not carried into the local evaluation.

> **Read these numbers with care.** PlantVillage contains clean laboratory photos, and several photos of the same leaf can end up in both the training and the test set. Scores around 99 % on this benchmark do **not** predict accuracy on real field photos. The notebook therefore also measures near-duplicate leakage, re-trains on a leakage-free *group split*, and lets you test your own phone photos. Add the group-split and field-photo results here once you have them.

---

## 🛠️ Tech stack

| Area | Technology |
|---|---|
| Deep learning | PyTorch, torchvision (ResNet18, MobileNetV3-Small) |
| Explainability | Grad-CAM |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React 18, Vite (plain CSS, no UI framework) |
| Experiment tracking & registry | MLflow |
| Data versioning & pipeline | Git, DVC |
| Model monitoring | PSI / KS drift tests, EvidentlyAI (optional), Plotly |
| System monitoring | prometheus-client, psutil, Prometheus, Grafana |
| Human review | Streamlit |
| Orchestration | Apache Airflow (weekly DAG, run in Docker) |
| CI / CD | GitHub Actions (ruff, pytest, image build and push to GHCR) |
| Packaging & tests | Docker, pytest |

---

## 📂 Project structure

```text
AgriCare-AI/
├── params.yaml                  # all hyper-parameters and thresholds (validated at start-up)
├── dvc.yaml  dvc.lock           # validate -> split -> train -> evaluate -> reference -> monitor
├── data/raw.dvc                 # DVC pointer to the versioned dataset
├── review_app.py                # Streamlit expert review queue
├── backend/app/
│   ├── main.py                  # FastAPI: /health /classes /predict /feedback /monitoring/summary /metrics
│   └── metrics.py               # Prometheus metrics (HTTP, predictions, CPU, memory)
├── frontend/                    # React + Vite app (fr / ar / en, RTL, camera, Grad-CAM slider)
│   └── src/components/          # Home, Preview, Loading, Result, Feedback, CompareSlider, Gauge, ...
├── src/agricare/
│   ├── config.py                # params loading and validation
│   ├── data/                    # validate.py, split.py, dataset.py
│   ├── models.py                # ResNet18, MobileNetV3-Small
│   ├── train.py  evaluate.py  compare.py  register_model.py
│   ├── explain/gradcam.py       # Grad-CAM + heatmap overlay
│   ├── inference/               # predictor, image quality gates, curated knowledge, labels
│   └── mlops/                   # store, tracking, drift, dashboard, reference,
│                                #   retrain, promote, import_colab
├── knowledge/diseases.json      # curated farmer text (fr / ar / en) - to be verified by an agronomist
├── airflow/                     # Airflow Dockerfile and the weekly DAG (dags/)
├── monitoring/                  # Prometheus config and provisioned Grafana dashboard
├── .github/workflows/           # ci.yml (lint + tests), cd.yml (build + push images)
├── notebooks/                   # Colab notebooks used for training
├── scripts/                     # install_model.py, setup_dvc.bat / .sh, simulate_traffic.py,
│                                #   log_eval_to_mlflow.py, calibrate_thresholds.py
├── tests/                       # pytest suite (API, metrics, models, validation, MLOps loop)
├── docs/                        # MLOPS.md, DEFENSE.md
├── Dockerfile  docker-compose.yml  docker-compose.airflow.yml  docker-compose.prod.yml
└── requirements.txt  requirements-mlops.txt  requirements-serve.txt
```

The dataset, the trained weights, the MLflow database and any user photos are **not** stored in Git (see [Getting started](#-getting-started)). The dataset is versioned with DVC.

---

## 🚀 Getting started

### Prerequisites
- Python 3.10 – 3.12 (very new versions such as 3.14 may lack wheels for some packages)
- Node.js 18+
- Docker Desktop (for Prometheus, Grafana and Airflow)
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
Download **`Plant_leaf_diseases_dataset_without_augmentation.zip`** from Mendeley Data (DOI [10.17632/tywbtsjrjv.1](https://data.mendeley.com/datasets/tywbtsjrjv/1)). Use the *without augmentation* version: augmentation is applied inside the training pipeline, which avoids leakage. Put the class folders directly inside `data/raw` (the path set in `params.yaml`, `data.raw_dir`). Training happens in Colab, so you only need the data locally if you want to run training, evaluation or the monitoring reference on your own machine.

If the dataset is already in the DVC remote, `dvc pull` restores it.

### 3. Train the models (Google Colab)
Open the notebook in [`notebooks/`](notebooks/) in Colab, choose **Runtime → Change runtime type → T4 GPU**, and run the cells from top to bottom. It downloads the data, trains the models, evaluates them, checks for leakage and downloads `agricare_models.zip`. Training progress is saved to Google Drive, so a disconnection resumes from the last epoch.

### 4. Install the trained model into the project

```bash
python scripts/install_model.py "path/to/agricare_models.zip" --model resnet18
# or: --model mobilenet_v3_small
```
This copies `best.pt` to `checkpoints/<model>/`, verifies it loads, and points `params.yaml` at it. The API serves whichever model `params.yaml` names, so check afterwards that `inference.model_name` is the model you intend to serve (ResNet18 in this project).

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
| `GET` | `/metrics` | Prometheus metrics (see [Monitoring](#-monitoring)) |

```bash
curl -F "file=@leaf.jpg" "http://127.0.0.1:8000/predict?lang=en"
```

---

## 🔁 MLOps

| Step | Command |
|---|---|
| Data validation and split | `python -m agricare.data.validate` then `python -m agricare.data.split` |
| Version the data with DVC (Windows) | `scripts\setup_dvc.bat` once, then `dvc repro`, `dvc push`, `dvc dag`, `dvc status` |
| Version the data with DVC (bash) | `bash scripts/setup_dvc.sh` once, then `dvc repro` |
| Evaluate a model on the test split | `python -m agricare.evaluate --model resnet18` (or `mobilenet_v3_small`) |
| Compare the models | `python -m agricare.compare` → `reports/model_comparison.md` |
| Log evaluations as MLflow runs (registry untouched) | `python scripts/log_eval_to_mlflow.py` |
| Register the model to serve | `python -m agricare.register_model --model resnet18` |
| Put Colab runs into MLflow | `python -m agricare.mlops.import_colab "agricare_models.zip" --register` |
| Browse experiments | `mlflow ui --backend-store-uri sqlite:///mlflow.db` (run it from the project root) |
| Monitoring baseline | `python -m agricare.mlops.reference` |
| Drift report | `python -m agricare.mlops.drift` → `reports/drift_report.html` |
| Dashboard | `python -m agricare.mlops.dashboard` → `reports/dashboard.html` |
| Expert review queue | `streamlit run review_app.py` |
| Retrain on feedback | `python -m agricare.mlops.retrain --model resnet18` |
| Promote the challenger | `python -m agricare.mlops.promote` |
| Weekly automation | `airflow/dags/agricare_mlops_dag.py` |

**Versioning.** Git versions the code, `params.yaml` and `dvc.yaml`. DVC versions the dataset (`data/raw.dvc`) and the pipeline (`dvc.lock`), with a remote for the data. The evaluation runs logged to MLflow carry the tags `git_sha` and `dvc_data`, which link a result to the code commit and the data version.

**Experiments and registry.** MLflow holds two experiments: `agricare-ai` (one evaluation run per model, with parameters, test metrics and report artifacts) and `agricare-monitoring` (one run per drift check). The registered model `agricare-plant-disease` has the alias `production` on the version the API serves. Register the model you serve last, because `register_model` moves the `production` alias to the version it registers.

How the retraining loop protects model quality:
- It refuses to run until enough labelled photos exist (`retrain.min_feedback`).
- Feedback is mixed with replayed original training images to avoid forgetting.
- The challenger must not lose more than `promote_tolerance` macro-F1 on the original test split **and** must not be worse on a holdout of the feedback photos.
- An agronomist's label always overrides a farmer's label for the same photo.
- Promotion is manual by default; the previous model is kept as `best_prev_<time>.pt` for rollback.

---

## 📈 Monitoring

**System level** (Prometheus and Grafana, started by `docker compose up`): the API exposes `/metrics` with requests and latency per route, error codes, API process CPU and memory (`agricare_process_*`), machine CPU and memory (`agricare_system_*`), and model metrics: predictions by outcome (`ok`, `low_confidence`, `unknown`, `invalid_image`), a confidence histogram and inference time. Grafana provisions the dashboard "AgriCare AI - system and model".

| Tool | URL |
|---|---|
| Raw metrics | http://localhost:8000/metrics |
| Prometheus (targets) | http://localhost:9090/targets |
| Grafana | http://localhost:3000 |

**Model level:** the drift report compares production traffic (`logs/predictions.jsonl`) with a reference built from validation images, using PSI and KS on image-quality features, confidence and predicted class. Alerts fire at `psi_alert` 0.2 or when `drift_share_alert` 30 % of the features drift, and only with at least 30 production rows. Results go to `reports/drift_report.html`, to the dashboard and to MLflow. `/monitoring/summary` adds latency percentiles and accuracy on labelled feedback.

Generate traffic to fill the charts: `python scripts/simulate_traffic.py --images-dir "<folder with leaf photos>" --n 100`. With PlantVillage traffic against a PlantVillage reference the drift stays near zero; send blurred, dark or overexposed photos to see an alert fire.

---

## 🛫 Orchestration and continuous training

The weekly DAG `agricare_weekly_mlops` runs `drift_report`, `dashboard`, `enough_feedback` and `retrain_challenger`, with an optional `promote_if_better` task. Airflow runs in Docker:

```bash
docker compose -f docker-compose.airflow.yml up --build     # UI on http://localhost:8081 (admin / admin)
```

Error handling in the DAG:
- two retries with exponential backoff;
- a 3 hour `execution_timeout` that kills a hung task;
- an `on_failure_callback` (`notify_failure`) that appends to `logs/pipeline_failures.jsonl` once all retries are used;
- `max_active_runs=1`, so two weekly loops never overlap;
- a `ShortCircuitOperator` gate that skips retraining unless at least `retrain.min_feedback` (100) labelled photos exist; a skipped task is shown in pink and is not a failure;
- a fallback on the promotion task, so a rejected challenger does not fail the run.

---

## 🔄 CI/CD

- **CI** (`.github/workflows/ci.yml`): on every push to master and on pull requests, `ruff` checks for real errors (syntax, undefined names, imports) and `pytest` runs the full test suite with the CPU build of PyTorch. Outdated runs on the same branch are cancelled.
- **CD** (`.github/workflows/cd.yml`): after CI succeeds on master (or by hand from the Actions tab), the workflow builds the API image, smoke-tests that the app imports with all its dependencies, then pushes `agricare-ai-api` and `agricare-ai-web` to `ghcr.io/mouhamed-aziz-mejri`, tagged `latest` and with the short commit hash. It uses the built-in `GITHUB_TOKEN`, so no secret is needed. It publishes images only; it does not deploy to a server.
- **Run the published images:** `docker compose -f docker-compose.prod.yml pull` then `up -d`. The model is not baked into the image; it is mounted from `./checkpoints`.
- **Continuous training:** the Airflow DAG above plus `retrain` and `promote` (see [MLOps](#-mlops)).

---

## ⚙️ Configuration

Everything lives in [`params.yaml`](params.yaml) and is validated at start-up.

| Section | Examples |
|---|---|
| `data` | raw data folder, image size, split ratios, excluded classes |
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
The suite (22 tests) covers image-quality validation, the knowledge base, checkpoint loading and Grad-CAM for each model type, the prediction and feedback API (including invalid requests), the Prometheus `/metrics` endpoint, the review queue, drift detection and the dashboard. Tests run in an isolated temporary folder and need no dataset or trained weights. The same suite runs in CI.

---

## 🐳 Docker

```bash
docker compose up --build        # web app on http://localhost:8080, API on http://localhost:8000,
                                 # Prometheus on :9090, Grafana on :3000
```
Requires `checkpoints/resnet18/best.pt` on the host (it is mounted into the API container). The API image has been built and run locally: `/health` and `/metrics` respond with the model loaded.

---

## ⚠️ Limitations and responsible use

- **Lab images:** PlantVillage photos are clean and uniform. Field performance will be lower, and the drift report is expected to raise alerts on real photos.
- **Possible leakage:** near-duplicate photos of the same leaf can inflate benchmark scores. Report the group-split score as well.
- **Scope:** only the 14 species / 38 classes of the dataset are supported; other plants should end as `unknown`.
- **Confidence is not correctness:** softmax scores are not calibrated; thresholds were set by hand and should be recalibrated with real photos (`scripts/calibrate_thresholds.py`).
- **Advice text:** the knowledge base is generic until reviewed by an agronomist using verified Tunisian sources. No chemical treatments are generated.
- **Privacy:** photos are stored only when a result was uncertain or the user sends feedback (a consent notice is shown). Never publish `data/feedback/` or `data/review_queue/`.
- **Feedback quality:** farmer feedback can be wrong; only expert labels are fully trusted.
- **Monitoring scope:** data drift is automated; concept drift is only approximated through accuracy on expert-labelled feedback.
- **MLflow history:** both models were trained on Colab before MLflow logging was connected, so the runs hold evaluation results and artifacts but not per-epoch curves.
- **Validation status:** the MLOps loop, API and UI were validated on a small synthetic dataset, the automated tests and the PlantVillage test split. Real-traffic behaviour has not been measured yet.

---

## 🗺️ Roadmap

- [ ] Collect real field photos from Tunisian farms and rebuild the drift reference from them
- [ ] Add an explicit "not a leaf / background" class or an out-of-distribution detector
- [ ] Calibrate confidence scores (temperature scaling)
- [ ] Agronomist-verified advice for every class, including local crops (olive, citrus, date palm)
- [ ] On-device model (ONNX / TFLite) for offline use
- [ ] Deploy the published images to a server and a public demo
- [ ] Log training curves to MLflow by retraining with MLflow enabled

---

## 👥 Authors, data and references

**Authors:** Mouhamed Aziz Mejri and Aziz Trabelsi — academic project, 2025–2026.

**Data:** J. Arun Pandian and G. Geetharamani, *Data for: Identification of Plant Leaf Diseases Using a 9-layer Deep Convolutional Neural Network*, Mendeley Data, 2019. DOI [10.17632/tywbtsjrjv.1](https://data.mendeley.com/datasets/tywbtsjrjv/1). Please check the dataset page for its license and citation requirements.

**References**
- D. P. Hughes and M. Salathé, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*, 2015. <https://arxiv.org/abs/1511.08060>
- R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, 2017.
- MLflow — <https://mlflow.org/> · DVC — <https://dvc.org/>

**License:** no license file has been added yet. Add a `LICENSE` file (for example MIT) if you want others to reuse the code.
