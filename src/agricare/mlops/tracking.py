"""MLflow helpers shared by import_colab, retrain and promote."""
import subprocess
from pathlib import Path

import numpy as np


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return "no-git"


def dvc_data_version() -> str:
    """md5 of the DVC-tracked raw dataset (data/raw.dvc), so a run records which data it saw."""
    p = Path("data/raw.dvc")
    if p.exists():
        for line in p.read_text().splitlines():
            if "md5:" in line:
                return line.split("md5:")[1].strip()
    return "untracked"


def setup(params: dict, experiment: str = None):
    import mlflow
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(experiment or params["mlflow"]["experiment"])
    return mlflow


def common_tags(extra: dict = None) -> dict:
    return {"git_sha": git_sha(), "dvc_data": dvc_data_version(), **(extra or {})}


def register_model(model, img_size: int, registered_name: str, alias: str):
    """Log a torch model inside the CURRENT mlflow run, register it and set an alias. Returns the version number."""
    import mlflow.pytorch
    from mlflow.tracking import MlflowClient

    example = np.zeros((1, 3, img_size, img_size), dtype=np.float32)
    kwargs = dict(artifact_path="model", registered_model_name=registered_name, input_example=example)
    try:                                   # MLflow >= 3 defaults to 'pt2'; plain pickle is simpler here
        mlflow.pytorch.log_model(model, serialization_format="pickle", **kwargs)
    except TypeError:                      # older MLflow
        mlflow.pytorch.log_model(model, **kwargs)
    client = MlflowClient()
    latest = max(client.search_model_versions(f"name='{registered_name}'"), key=lambda v: int(v.version))
    client.set_registered_model_alias(registered_name, alias, latest.version)
    return int(latest.version)
