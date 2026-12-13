"""Load and validate params.yaml (the 'parameter validation' step of the MLOps pipeline)."""
from pathlib import Path
import yaml


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    validate_params(params)
    return params


def validate_params(p: dict) -> None:
    split = p["data"]["split"]
    total = split["train"] + split["val"] + split["test"]
    assert abs(total - 1.0) < 1e-6, f"split ratios must sum to 1, got {total}"
    assert p["data"]["img_size"] >= 64, "img_size too small"
    assert p["train"]["batch_size"] > 0, "batch_size must be positive"
    cnn, rn = p["models"]["cnn"], p["models"]["resnet18"]
    assert cnn["epochs"] > 0 and cnn["lr"] > 0, "invalid CNN params"
    assert rn["epochs_frozen"] >= 0 and rn["epochs_finetune"] >= 0, "invalid ResNet epochs"
    assert rn["epochs_frozen"] + rn["epochs_finetune"] > 0, "ResNet needs at least one epoch"
    if "retrain" in p:
        r = p["retrain"]
        assert r["min_feedback"] > 0 and 0 < r["holdout_frac"] < 0.5, "invalid retrain params"
        assert r["epochs"] > 0 and r["lr"] > 0, "invalid retrain epochs / lr"
    assert rn["lr_head"] > 0 and rn["lr_finetune"] > 0, "invalid ResNet learning rates"


def ensure_dir(path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
