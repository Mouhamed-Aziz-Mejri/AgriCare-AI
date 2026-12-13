"""Day 6: evaluate a trained model on the TEST split.

Metrics: accuracy, macro/weighted precision, recall, F1, confusion matrix, #params, training time.
Usage: python -m agricare.evaluate --model resnet18
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from tqdm import tqdm

from agricare.config import ensure_dir, load_params
from agricare.data.dataset import make_loader
from agricare.models import build_model, count_params


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    preds, labels = [], []
    for x, y in tqdm(loader, desc="test"):
        preds.append(model(x.to(device)).argmax(1).cpu())
        labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(labels).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    ap.add_argument("--params", default="params.yaml")
    args = ap.parse_args()

    params = load_params(args.params)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(params["train"]["checkpoint_dir"]) / args.model
    ckpt_path = ckpt_dir / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(
            f"Checkpoint not found: {ckpt_path.resolve()}\n"
            f"Train first:  python -m agricare.train --model {args.model}\n"
            "(run from the folder that contains params.yaml)"
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    classes = ckpt["class_names"]

    model = build_model(args.model, len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    preds, labels = predict_all(model, make_loader(params, "test"), device)

    p_m, r_m, f_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    _, _, f_w, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    hist_path = ckpt_dir / "history.json"
    hist = json.load(open(hist_path)) if hist_path.exists() else {}

    metrics = {
        "model": args.model,
        "test_accuracy": float(accuracy_score(labels, preds)),
        "macro_precision": float(p_m), "macro_recall": float(r_m),
        "macro_f1": float(f_m), "weighted_f1": float(f_w),
        "num_params": count_params(model)[0],
        "train_time_sec": hist.get("train_time_sec"),
        "num_test_images": int(len(labels)),
    }
    reports = ensure_dir(params["train"]["reports_dir"])
    with open(reports / f"{args.model}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(reports / f"{args.model}_classification_report.json", "w") as f:
        json.dump(classification_report(labels, preds, labels=range(len(classes)),
                                        target_names=classes, output_dict=True, zero_division=0), f, indent=2)

    # confusion matrix (row-normalised)
    cm = confusion_matrix(labels, preds, labels=range(len(classes))).astype(float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=6)
    ax.set_yticks(range(len(classes)), classes, fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Confusion matrix – {args.model}")
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(reports / f"{args.model}_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
