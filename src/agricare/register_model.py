"""Day 11: log the selected model + test metrics to MLflow and register it as 'production'.

Usage: python -m agricare.register_model --model resnet18
Then:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import mlflow.pytorch
import torch
from mlflow.tracking import MlflowClient

from agricare.config import load_params
from agricare.models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], default="resnet18")
    ap.add_argument("--name", default="agricare-plant-disease")
    args = ap.parse_args()

    params = load_params()
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment"])

    ckpt = torch.load(Path(params["train"]["checkpoint_dir"]) / args.model / "best.pt", map_location="cpu")
    model = build_model(args.model, len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    metrics = json.load(open(Path(params["train"]["reports_dir"]) / f"{args.model}_metrics.json"))

    with mlflow.start_run(run_name=f"register-{args.model}"):
        mlflow.log_params({"model": args.model, "img_size": ckpt["img_size"],
                           "num_classes": len(ckpt["class_names"])})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.log_artifact(str(Path(params["data"]["splits_dir"]) / "classes.json"))
        mlflow.log_artifacts(params["train"]["reports_dir"], artifact_path="reports")
        example = np.zeros((1, 3, ckpt["img_size"], ckpt["img_size"]), dtype=np.float32)
        kwargs = dict(artifact_path="model", registered_model_name=args.name, input_example=example)
        try:   # MLflow >= 3 defaults to the 'pt2' format; plain pickle is simpler and portable here
            mlflow.pytorch.log_model(model, serialization_format="pickle", **kwargs)
        except TypeError:   # older MLflow without the serialization_format argument
            mlflow.pytorch.log_model(model, **kwargs)

    client = MlflowClient()
    latest = max(client.search_model_versions(f"name='{args.name}'"), key=lambda v: int(v.version))
    client.set_registered_model_alias(args.name, "production", latest.version)
    print(f"Registered {args.name} v{latest.version} with alias 'production'")


if __name__ == "__main__":
    main()
