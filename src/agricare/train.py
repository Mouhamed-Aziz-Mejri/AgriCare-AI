"""Day 4-7: training for the CNN baseline and ResNet18 transfer learning.

Usage:  python -m agricare.train --model cnn
        python -m agricare.train --model resnet18
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from agricare.config import ensure_dir, load_params
from agricare.data.dataset import load_class_names, make_loader
from agricare.models import build_model, count_params, set_trainable


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None, desc=""):
    train = optimizer is not None
    model.train(train)
    total_loss, preds_all, labels_all = 0.0, [], []
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, desc=desc, leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds_all.append(out.argmax(1).cpu())
            labels_all.append(y.cpu())
    preds, labels = torch.cat(preds_all).numpy(), torch.cat(labels_all).numpy()
    return {
        "loss": total_loss / len(labels),
        "acc": float((preds == labels).mean()),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def get_phases(name, mp):
    """Each phase: (label, epochs, lr, trainable-prefixes)."""
    if name == "cnn":
        return [("train", mp["epochs"], mp["lr"], None)]
    phases = []
    if mp["epochs_frozen"] > 0:
        phases.append(("head", mp["epochs_frozen"], mp["lr_head"], ["fc"]))
    if mp["epochs_finetune"] > 0:
        phases.append(("finetune", mp["epochs_finetune"], mp["lr_finetune"], mp["unfreeze"]))
    return phases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18"], required=True)
    ap.add_argument("--params", default="params.yaml")
    args = ap.parse_args()

    params = load_params(args.params)
    seed_everything(params["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    classes = load_class_names(params["data"]["splits_dir"])
    train_loader = make_loader(params, "train")
    val_loader = make_loader(params, "val")

    mp = params["models"][args.model]
    model = build_model(args.model, len(classes), pretrained=mp.get("pretrained", True)).to(device)
    criterion = nn.CrossEntropyLoss()
    out_dir = ensure_dir(Path(params["train"]["checkpoint_dir"]) / args.model)

    # --- optional MLflow tracking ---
    mlf = None
    if params["mlflow"]["enabled"]:
        try:
            import mlflow
            mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
            mlflow.set_experiment(params["mlflow"]["experiment"])
            mlflow.start_run(run_name=args.model)
            mlflow.log_params({"model": args.model, "seed": params["seed"],
                               "img_size": params["data"]["img_size"],
                               "batch_size": params["train"]["batch_size"],
                               **{f"{k}": str(v) for k, v in mp.items()}})
            mlf = mlflow
        except Exception as e:  # noqa: BLE001
            print(f"MLflow disabled ({e})")

    history, best_f1, global_epoch = [], -1.0, 0
    t0 = time.time()
    for phase, epochs, lr, prefixes in get_phases(args.model, mp):
        set_trainable(model, prefixes)
        total, trainable = count_params(model)
        print(f"\n=== Phase '{phase}': {epochs} epochs, lr={lr}, trainable params={trainable:,}/{total:,}")
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=lr, weight_decay=mp["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        bad_epochs = 0
        for ep in range(1, epochs + 1):
            global_epoch += 1
            tr = run_epoch(model, train_loader, criterion, device, optimizer, f"train {global_epoch}")
            va = run_epoch(model, val_loader, criterion, device, None, f"val {global_epoch}")
            scheduler.step()
            rec = {"epoch": global_epoch, "phase": phase, "train": tr, "val": va}
            history.append(rec)
            print(f"[{global_epoch}] train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
                  f"val loss {va['loss']:.4f} acc {va['acc']:.4f} macroF1 {va['macro_f1']:.4f}")
            if mlf:
                mlf.log_metrics({"train_loss": tr["loss"], "train_acc": tr["acc"],
                                 "val_loss": va["loss"], "val_acc": va["acc"],
                                 "val_macro_f1": va["macro_f1"]}, step=global_epoch)
            if va["macro_f1"] > best_f1:
                best_f1, bad_epochs = va["macro_f1"], 0
                torch.save({"model_name": args.model, "state_dict": model.state_dict(),
                            "class_names": classes, "img_size": params["data"]["img_size"],
                            "val_macro_f1": best_f1, "epoch": global_epoch}, out_dir / "best.pt")
            else:
                bad_epochs += 1
                if bad_epochs >= params["train"]["patience"]:
                    print(f"Early stopping in phase '{phase}'")
                    break

    train_time = time.time() - t0
    total, _ = count_params(model)
    summary = {"model": args.model, "best_val_macro_f1": best_f1, "train_time_sec": round(train_time, 1),
               "num_params": total, "epochs_run": global_epoch, "history": history}
    with open(out_dir / "history.json", "w") as f:
        json.dump(summary, f, indent=2)
    if mlf:
        mlf.log_metrics({"best_val_macro_f1": best_f1, "train_time_sec": train_time})
        mlf.log_artifact(str(out_dir / "history.json"))
        mlf.end_run()
    print(f"\nDone in {train_time/60:.1f} min. Best val macro-F1: {best_f1:.4f} -> {out_dir/'best.pt'}")


if __name__ == "__main__":
    main()
