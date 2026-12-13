"""Log the models you trained in Colab into MLflow (they were trained without it).
Creates one run per model: parameters, per-epoch curves, final test metrics, artifacts, and (optional) registers the best one.

    python -m agricare.mlops.import_colab "C:/Users/you/Downloads/agricare_models.zip"
    python -m agricare.mlops.import_colab path/to/unzipped_folder --register
Expects the Colab output: <model>/best.pt, <model>/history.json, classes.json, model_comparison.csv, *.png (optional).
"""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import torch

from agricare.config import load_params
from agricare.mlops import tracking
from agricare.models import build_model


def find_models(root: Path) -> list:
    return sorted(p.parent for p in root.rglob("history.json") if (p.parent / "best.pt").exists())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="agricare_models.zip from Colab, or the unzipped folder")
    ap.add_argument("--register", action="store_true", help="register the best model (by test macro-F1) with alias 'production'")
    args = ap.parse_args(argv)

    params = load_params()
    src, tmp = Path(args.source), None
    if src.suffix.lower() == ".zip":
        tmp = tempfile.mkdtemp()
        zipfile.ZipFile(src).extractall(tmp)
        src = Path(tmp)
    model_dirs = find_models(src)
    if not model_dirs:
        raise SystemExit("No <model>/best.pt + history.json found. Pass the Colab output zip/folder.")

    comparison = {}
    cmp_csv = next(iter(src.rglob("model_comparison.csv")), None)
    if cmp_csv is not None:
        comparison = {r["model"]: r for r in pd.read_csv(cmp_csv).to_dict("records")}

    mlflow = tracking.setup(params)
    scores = {}
    for md in model_dirs:
        name = md.name
        h = json.loads((md / "history.json").read_text())
        ck = torch.load(md / "best.pt", map_location="cpu")
        with mlflow.start_run(run_name=f"colab-{name}"):
            mlflow.set_tags(tracking.common_tags({"source": "colab", "model": name}))
            mlflow.log_params({"model": name, "img_size": ck["img_size"], "num_classes": len(ck["class_names"]),
                               "epochs_run": h.get("epochs_run"), "num_params": h.get("num_params")})
            for e in h["history"]:                                           # training curves
                step = e["epoch"]
                mlflow.log_metrics({"train_loss": e["train"]["loss"], "train_acc": e["train"]["acc"],
                                    "val_loss": e["val"]["loss"], "val_acc": e["val"]["acc"],
                                    "val_macro_f1": e["val"]["macro_f1"]}, step=step)
            mlflow.log_metrics({"best_val_macro_f1": h["best_val_macro_f1"], "train_time_min": h["train_time_sec"] / 60})
            c = comparison.get(name)
            if c:
                for k in ("test_accuracy", "macro_precision", "macro_recall", "macro_f1"):
                    if k in c:
                        mlflow.log_metric(k, float(c[k]))
                scores[name] = float(c["macro_f1"])
            else:
                scores[name] = h["best_val_macro_f1"]
            mlflow.log_artifact(str(md / "history.json"))
            mlflow.log_artifact(str(md / "best.pt"), artifact_path="checkpoint")
            for png in list(md.glob("*.png")) + list(src.glob("*.png")):
                mlflow.log_artifact(str(png), artifact_path="plots")
            if (src / "classes.json").exists():
                mlflow.log_artifact(str(src / "classes.json"))
            print(f"logged run colab-{name}  (macro-F1 {scores[name]:.4f})")

    if args.register:
        best = max(scores, key=scores.get)
        ck = torch.load(next(m for m in model_dirs if m.name == best) / "best.pt", map_location="cpu")
        model = build_model(best, len(ck["class_names"]), pretrained=False)
        model.load_state_dict(ck["state_dict"])
        with mlflow.start_run(run_name=f"register-{best}"):
            mlflow.set_tags(tracking.common_tags({"source": "colab", "model": best}))
            v = tracking.register_model(model, ck["img_size"], params["retrain"]["registered_model"], "production")
        print(f"registered {best} as {params['retrain']['registered_model']} v{v} (alias production)")
    print("Browse: mlflow ui --backend-store-uri", params["mlflow"]["tracking_uri"])
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
