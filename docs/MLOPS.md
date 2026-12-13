# MLOps in AgriCare AI

Same building blocks as a production ML system: versioned data, tracked experiments, a model registry, a served model,
monitoring, a human review queue and a feedback-driven retraining loop.

```mermaid
flowchart LR
    A[PlantVillage data] --> B[Validate + split<br/>DVC stages]
    B --> C[Train in Colab<br/>ResNet18 / MobileNetV3]
    C --> D[(MLflow runs<br/>import_colab)]
    D --> E[(Model registry<br/>alias: production)]
    C --> F[best.pt -> FastAPI]
    F --> G[React app<br/>photo + Grad-CAM]
    G --> H[Prediction log<br/>no images]
    F -->|low confidence / unknown| I[Review queue photos]
    G -->|farmer: correct / wrong| J[(Feedback store)]
    I --> K[Streamlit review app<br/>agronomist labels]
    K --> J
    H --> L[Drift report PSI/KS + Evidently]
    H --> M[Plotly dashboard]
    L --> N[Airflow weekly DAG]
    J --> N
    N -->|enough labelled photos| O[Retrain challenger]
    O --> P{Beats champion?}
    P -->|yes| Q[promote -> best.pt + alias production]
    P -->|no| R[keep champion]
    Q --> F
```

| Lifecycle step (from the project report) | Where it is implemented |
|---|---|
| Data validation / dataset validation | `agricare.data.validate`, `agricare.data.split` (corrupt files, duplicates, leakage check) |
| Data versioning | `dvc.yaml`, `scripts/setup_dvc.sh` (`data/raw.dvc`) |
| Parameter validation | `agricare.config.validate_params` (`params.yaml`) |
| Experiment tracking | MLflow: `agricare.train`, **`agricare.mlops.import_colab`** (Colab runs), drift + retrain runs |
| Model registry | `agricare-plant-disease` with aliases `production` / `challenger` (`mlops.tracking`, `retrain`, `promote`) |
| Deployment | FastAPI `backend/app/main.py`, Dockerfile |
| Monitoring & validation | image-quality gates, **drift report** (`mlops.drift`), **dashboard** (`mlops.dashboard`), `/monitoring/summary` |
| Human-in-the-loop | low-confidence -> `review_app.py` (Streamlit) |
| Feedback & retraining | `POST /feedback`, `mlops.retrain` (champion vs challenger), `mlops.promote`, `airflow/dags/agricare_mlops_dag.py` |

## Commands (from the project root, venv active)
```bat
pip install -r requirements-mlops.txt

:: 1. put your Colab runs into MLflow (once)
python -m agricare.mlops.import_colab "C:\path\agricare_models.zip" --register
mlflow ui --backend-store-uri sqlite:///mlflow.db          :: http://127.0.0.1:5000

:: 2. monitoring baseline (needs data\splits\val.csv + data\raw and the model)
python -m agricare.mlops.reference

:: 3. after the app has had some traffic
python -m agricare.mlops.drift          :: reports\drift_report.html (+ evidently_drift_report.html if installed)
python -m agricare.mlops.dashboard      :: reports\dashboard.html
streamlit run review_app.py             :: expert labelling queue, http://localhost:8501

:: 4. feedback -> retraining (run where the dataset is, e.g. Colab)
python -m agricare.mlops.retrain --model resnet18       :: refuses until retrain.min_feedback labelled photos exist
python -m agricare.mlops.promote                        :: only if the challenger beat the champion
```
VS Code: Tasks -> `MLflow UI`, `Review app (expert)`, `Drift report`, `Dashboard`.

## Rules the retraining loop follows
- **Enough data first:** no retraining below `retrain.min_feedback` labelled photos.
- **No forgetting:** feedback is mixed with replayed original training images (`replay_ratio`).
- **Two gates before promotion:** the challenger may lose at most `promote_tolerance` macro-F1 on the original test split
  AND must not be worse on a holdout of the feedback photos.
- **Rollback:** `promote` keeps the old model as `best_prev_<time>.pt`.
- **Human control:** promotion is manual unless `AGRICARE_AUTO_PROMOTE=1` is set for Airflow.
- **Expert beats farmer:** an agronomist's label overrides farmer feedback for the same photo.

## Honest limitations (say these in the defense)
- The drift reference is PlantVillage (lab images); real field photos **will** drift. Once you have field photos, rebuild the reference from them.
- Farmer feedback can be wrong; only expert labels are fully trusted, hence the review queue.
- Photos are stored only if the farmer sends feedback or the result was uncertain (consent text is shown). Do not publish them.
- Evidently currently needs `pandas<3`; without it the built-in PSI/KS report is still produced.
- Retraining needs the dataset and (for speed) a GPU, so it is meant to run in Colab or on a server, not on a laptop CPU.
- Validated on a small synthetic dataset only (all code paths, 21 tests); not on real PlantVillage or real farmer traffic yet.
