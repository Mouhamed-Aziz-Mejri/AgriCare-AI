# AgriCare AI – Defense kit (Day 20–21)

## 1. System test checklist (Day 20)
| # | Test | Expected | Result |
|---|------|----------|--------|
| 1 | Sharp, well-lit PlantVillage leaf | status `ok`, correct class, heatmap on the lesion | |
| 2 | Same leaf, Gaussian-blurred | `invalid_image` (blurry), message in selected language | |
| 3 | Very dark / overexposed photo | `invalid_image` (too_dark / too_bright) | |
| 4 | Photo of a hand, a wall, the sky | `invalid_image` (not_leaf) or `unknown` – never a confident disease | |
| 5 | Leaf of a plant NOT in the 14 species | `unknown` or `low_confidence` (report what actually happens!) | |
| 6 | Real field photo of a known species | note accuracy drop vs PlantVillage (honest limitation) | |
| 7 | Switch FR → AR → EN on a result | text re-translated, layout flips RTL for Arabic | |
| 8 | Upload a .txt / > 8 MB file | clear error message, no crash | |
| 9 | Stop the API, press "Analyser" | network error message, app still usable | |
| 10 | Phone (Android + iOS), camera button | opens rear camera, result displayed | |

## 2. Five-minute demo script
1. Problem: late disease detection costs yield; experts are not always available (30 s).
2. Open the app on a phone, switch language to Arabic (RTL) (30 s).
3. Take a photo of a diseased leaf → result, confidence, Grad-CAM slider (90 s).
4. Show a blurry photo being rejected, and a non-leaf image → `unknown` (60 s).
5. Show MLflow UI (runs, registered model) and `dvc dag` (60 s).
6. Show the CNN vs ResNet18 comparison table and confusion matrix (60 s).

## 3. Mapping to the professor's expectations
- **Deep learning:** custom CNN baseline vs ResNet18 transfer learning (2-phase fine-tuning), macro-F1, confusion matrix.
- **Explainability:** Grad-CAM shown to the farmer in the interface.
- **MLOps:** DVC pipeline (`dvc.yaml`), MLflow tracking + Model Registry, parameter validation, data validation,
  leakage check, prediction logging, tests, Docker.
- **Research question:** answer with the comparison table (`reports/model_comparison.md`).

## 4. Limitations to state yourself (before the jury does)
- PlantVillage = clean lab images; field accuracy will be lower (see test 6).
- Near-duplicate photos of the same leaf can cross train/test splits and inflate scores.
- Softmax confidence is not a calibrated probability; thresholds were set by hand.
- Image-quality gates are heuristics; "not a leaf" detection is approximate.
- Advice text is generic unless verified by an agronomist; no pesticide recommendations are generated.
- Grad-CAM shows where the model looked, not proof that its reasoning is correct.

## 5. Future work
Real field dataset from Tunisian farms, an explicit "unknown/background" class or OOD detector,
confidence calibration, on-device model (TFLite/ONNX), feedback loop and retraining, more crops
(olive, citrus, date palm).

## 6. MLOps talking points (v4)
- Show MLflow UI: Colab runs imported, registry with `production` alias.
- Show `reports/dashboard.html` and `reports/drift_report.html` (explain why PlantVillage vs field photos drifts).
- Show the review app: an agronomist labels an uncertain photo; show `data/feedback/feedback.jsonl`.
- Explain the retraining gates (replay data, champion vs challenger, manual promotion, rollback file).
- State the limits: synthetic validation only, farmer labels can be wrong, consent for stored photos.
