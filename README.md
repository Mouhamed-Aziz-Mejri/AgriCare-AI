# AgriCare AI
Explainable deep-learning platform for plant disease detection (PyTorch · Grad-CAM · FastAPI · React · MLflow · DVC).

## Structure
```
params.yaml            all hyper-parameters (validated at start-up)
dvc.yaml               reproducible pipeline: validate → split → train → evaluate
src/agricare/
  config.py            params loading + parameter validation
  data/validate.py     corrupt files, duplicates, labels, class distribution  (Day 1-2)
  data/split.py        stratified 70/15/15 split + leakage check               (Day 3)
  data/dataset.py      preprocessing; augmentation on train only               (Day 3)
  models.py            Custom CNN baseline + ResNet18                          (Day 4-5)
  train.py             training, 2-phase fine-tuning, early stopping, MLflow   (Day 4-5)
  evaluate.py          accuracy / precision / recall / F1 / confusion matrix   (Day 6)
  compare.py           model comparison + selection                            (Day 7)
backend/app/main.py    FastAPI: /health /classes /predict /feedback /monitoring/summary                      (Day 9-10, 13)
src/agricare/explain/gradcam.py        Grad-CAM + heatmap overlay              (Day 8)
src/agricare/inference/                predictor, image validation, knowledge   (Day 9-13)
src/agricare/register_model.py         MLflow logging + Model Registry          (Day 11)
knowledge/diseases.json                curated fr/ar/en farmer text (to verify)
scripts/setup_dvc.sh                   DVC init + dataset tracking              (Day 12)
scripts/calibrate_thresholds.py        image-quality threshold helper
tests/                                 pytest suite                             (Day 14)
frontend/              React + Vite farmer app (fr/ar/en, RTL, camera, Grad-CAM slider)   (Week 3)
Dockerfile, docker-compose.yml        optional packaging (API + web)
docs/DEFENSE.md                       test checklist, demo script, limitations
notebooks/week1_colab.ipynb
```

## Run (local or Colab)
```bash
pip install -r requirements.txt && pip install -e .
# put the dataset in data/raw/<class_name>/*.jpg
python -m agricare.data.validate
python -m agricare.data.split
python -m agricare.train --model cnn
python -m agricare.train --model resnet18
python -m agricare.evaluate --model cnn
python -m agricare.evaluate --model resnet18
python -m agricare.compare
```
Or `dvc repro` once `git init && dvc init` has been run. View experiments with `mlflow ui`.

## Smoke test (no real data)
```bash
python tests/make_synthetic_data.py data/raw   # 3 fake classes
# set models.*.epochs low and num_workers: 0 in params.yaml, then run the pipeline above
```

## Notes
- PlantVillage is cleaner than field photos; benchmark scores will not equal real-world accuracy (see plan §5).
- Several photos in PlantVillage come from the same leaf, so near-duplicates may exist across splits.


## Week 2 – run the API
```bash
python -m agricare.register_model --model resnet18      # MLflow registry (optional)
mlflow ui --backend-store-uri sqlite:///mlflow.db       # browse experiments
bash scripts/setup_dvc.sh                               # DVC (one time)
uvicorn backend.app.main:app --reload                   # API at http://127.0.0.1:8000/docs
pytest -q                                               # API + validation tests
```
`POST /predict?lang=fr|ar|en` returns `status` = `ok | low_confidence | unknown | invalid_image`,
the prediction, top-3, quality checks, curated farmer info, and original/heatmap/overlay images (base64).
Predictions are logged (no images) to `logs/predictions.jsonl` for monitoring.

## Before the defense
- Replace generic advice in `knowledge/diseases.json` with entries verified by an agronomist / Tunisian source.
- Calibrate `inference:` thresholds in `params.yaml` with real phone photos.
- Softmax confidence is not calibrated; test the model on non-leaf and unseen-plant images and report the results.


## Week 3 – run the web app
```bash
# terminal 1 (project root) – API
uvicorn backend.app.main:app --reload --host 0.0.0.0
# terminal 2 – frontend
cd frontend && cp .env.example .env && npm install && npm run dev      # http://localhost:5173
```
Test on a phone on the same Wi-Fi: open `http://<your-PC-IP>:5173`, set `VITE_API_URL=http://<your-PC-IP>:8000`
in `frontend/.env`, and start the API with `AGRICARE_CORS="*"`.

Everything in containers: `docker compose up --build` → app on http://localhost:8080 (needs `checkpoints/resnet18/best.pt`).

## Verification status
Run end to end on a synthetic 3-class dataset (CPU, PyTorch 2.14, MLflow 3.18, DVC 3.67):
validate → split → train (CNN + ResNet18, 2-phase) → evaluate → compare via `dvc repro`;
MLflow tracking + Model Registry (`register_model`); live FastAPI `/health` + `/predict` incl. Grad-CAM and CORS;
`pytest` 11/11. NOT yet run: training on the real PlantVillage dataset with pretrained weights,
the React UI in a real browser/phone, and the Docker builds.

## Dataset (Mendeley tywbtsjrjv v1)
Use `Plant_leaf_diseases_dataset_without_augmentation.zip`. Unzip anywhere and set `data.raw_dir` in `params.yaml`;
wrapper folders are detected automatically. Expect ~54-55k valid images / 38 classes (Background class excluded by default).

## Install the models trained in Colab (final step)
1. In Colab, section 12 downloads `agricare_models.zip` (also kept in Google Drive > `agricare-models`).
2. From the project root in VS Code:
```bash
python scripts/install_model.py "C:/Users/<you>/Downloads/agricare_models.zip" --model resnet18
# or:  --model mobilenet_v3_small
```
This copies `best.pt` to `checkpoints/<model>/`, `classes.json` to `data/splits/`, verifies the checkpoint loads,
and updates `params.yaml` so the API serves that model. Then run the app (Tasks: Run Task -> Run app).
Models are `.pt` files (PyTorch format) - no `.pkl` needed.

## Frontend design (v2)
Viewfinder-style interface: camera-frame capture area (drag & drop / paste on desktop), Photo > Analysis > Result stepper,
two-column result on desktop (sticky photo + Grad-CAM slider with influence legend), thumb-zone action bar on phones,
confidence ring, recent scans kept on the device only (localStorage), full RTL support for Arabic.

## MLOps loop (v4)
Feedback API + UI, expert review app, drift report, dashboard, champion/challenger retraining, Airflow DAG and MLflow import of
Colab runs. See **docs/MLOPS.md** (diagram, commands, rules, limitations). New dependencies: `pip install -r requirements-mlops.txt`.
