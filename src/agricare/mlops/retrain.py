"""Feedback -> retraining. Fine-tunes the CURRENT model on labelled feedback photos (+ replay of original training data),
then compares CHAMPION (current best.pt) with CHALLENGER on
  (a) the original test split (must not get worse by more than promote_tolerance macro-F1) and
  (b) a holdout of the feedback photos (must not be worse).
Writes checkpoints/<model>/challenger.pt and reports/retrain_result.json; registers the challenger in MLflow.
Needs the dataset (data/raw + data/splits) -> run it where the data is (Colab / a GPU machine).

    python -m agricare.mlops.retrain --model resnet18            # refuses if fewer than retrain.min_feedback photos
    python -m agricare.mlops.retrain --model resnet18 --force
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from agricare.config import ensure_dir, load_params
from agricare.data.dataset import LeafDataset, get_transforms
from agricare.mlops import store, tracking
from agricare.models import build_model, count_params, set_trainable
from agricare.train import run_epoch

UNFREEZE = {"resnet18": ["layer4.", "fc"], "mobilenet_v3_small": ["features.12.", "classifier"], "cnn": None}


def class_names_for(params) -> list:
    p = Path(params["data"]["splits_dir"]) / "classes.json"
    if p.exists():
        return json.loads(p.read_text())
    ck = Path(params["inference"]["checkpoint"])
    return torch.load(ck, map_location="cpu")["class_names"] if ck.exists() else []


def count_labeled_feedback(params=None) -> int:
    params = params or load_params()
    return len(store.labeled_feedback(class_names_for(params)))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        P.append(model(x.to(device)).argmax(1).cpu()); Y.append(y)
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def metrics(P, Y):
    return {"acc": float(accuracy_score(Y, P)), "macro_f1": float(f1_score(Y, P, average="macro", zero_division=0))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "resnet18", "mobilenet_v3_small"], default="resnet18")
    ap.add_argument("--force", action="store_true", help="ignore min_feedback")
    args = ap.parse_args(argv)

    params = load_params()
    rt, d, seed = params["retrain"], params["data"], params["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(params["train"]["checkpoint_dir"]) / args.model / "best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"Champion not found: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location=device)
    classes, img_size = ck["class_names"], ck["img_size"]

    fb = pd.DataFrame(store.labeled_feedback(classes))
    print(f"labelled feedback photos: {len(fb)} (need {rt['min_feedback']})")
    if len(fb) < rt["min_feedback"] and not args.force:
        print("Not enough feedback yet -> nothing to do."); return {"status": "skipped", "n_feedback": len(fb)}
    if len(fb) < 4:
        raise SystemExit("Need at least 4 labelled photos even with --force.")

    # ---- data ----
    fb = fb.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_hold = max(1, int(len(fb) * rt["holdout_frac"]))
    fb_hold, fb_train = fb.iloc[:n_hold], fb.iloc[n_hold:]
    raw = Path(d["raw_dir"])
    def orig(split):  # original splits -> absolute paths
        df = pd.read_csv(Path(d["splits_dir"]) / f"{split}.csv")
        df["path"] = [str((raw / p).resolve()) for p in df["path"]]
        return df
    tr, va, te = orig("train"), orig("val"), orig("test")
    n_replay = min(len(tr), max(rt["replay_min"], int(rt["replay_ratio"] * len(fb_train))))
    train_df = pd.concat([fb_train[["path", "label"]], tr.sample(n_replay, random_state=seed)], ignore_index=True)
    val_df = va.sample(min(rt["val_cap"], len(va)), random_state=seed)
    test_df = te.sample(min(rt["test_cap"], len(te)), random_state=seed)

    tmp = ensure_dir("data/retrain")
    frames = {"train": train_df, "val": val_df, "test": test_df, "hold": fb_hold[["path", "label"]]}
    bs, nw = params["train"]["batch_size"], params["train"]["num_workers"]
    loaders = {}
    for name, df in frames.items():
        df.to_csv(tmp / f"{name}.csv", index=False)
        ds = LeafDataset(tmp / f"{name}.csv", ".", classes, get_transforms(img_size, train=(name == "train")))
        loaders[name] = DataLoader(ds, batch_size=bs, shuffle=(name == "train"), num_workers=nw)
    print(f"train {len(train_df)} (feedback {len(fb_train)} + replay {n_replay}) | val {len(val_df)} | test {len(test_df)} | holdout {len(fb_hold)}")

    # ---- champion scores ----
    champion = build_model(args.model, len(classes), pretrained=False).to(device)
    champion.load_state_dict(ck["state_dict"])
    champ = {"test": metrics(*predict(champion, loaders["test"], device)), "hold": metrics(*predict(champion, loaders["hold"], device))}

    # ---- fine-tune challenger ----
    challenger = build_model(args.model, len(classes), pretrained=False).to(device)
    challenger.load_state_dict(ck["state_dict"])
    set_trainable(challenger, UNFREEZE[args.model])
    opt = torch.optim.AdamW([p for p in challenger.parameters() if p.requires_grad], lr=rt["lr"], weight_decay=1e-4)
    crit, best_f1, best_state, t0 = nn.CrossEntropyLoss(), -1.0, None, time.time()
    for ep in range(1, rt["epochs"] + 1):
        tr_m = run_epoch(challenger, loaders["train"], crit, device, opt, f"train {ep}")
        va_m = run_epoch(challenger, loaders["val"], crit, device, None, f"val {ep}")
        print(f"[{ep}] train acc {tr_m['acc']:.4f} | val acc {va_m['acc']:.4f} macroF1 {va_m['macro_f1']:.4f}")
        if va_m["macro_f1"] > best_f1:
            best_f1, best_state = va_m["macro_f1"], {k: v.detach().clone() for k, v in challenger.state_dict().items()}
    challenger.load_state_dict(best_state)
    chal = {"test": metrics(*predict(challenger, loaders["test"], device)), "hold": metrics(*predict(challenger, loaders["hold"], device))}

    drop = champ["test"]["macro_f1"] - chal["test"]["macro_f1"]
    promote = bool(drop <= rt["promote_tolerance"] and chal["hold"]["acc"] >= champ["hold"]["acc"])
    result = {"model": args.model, "n_feedback": int(len(fb)), "champion": champ, "challenger": chal, "test_f1_drop": round(drop, 5),
              "promote": promote, "challenger_path": None, "registered_version": None, "train_min": round((time.time() - t0) / 60, 2)}

    out = ckpt_path.parent / "challenger.pt"
    torch.save({"model_name": args.model, "state_dict": challenger.state_dict(), "class_names": classes, "img_size": img_size,
                "val_macro_f1": best_f1, "epoch": rt["epochs"], "trained_on_feedback": int(len(fb))}, out)
    result["challenger_path"] = out.as_posix()

    if params["mlflow"]["enabled"]:
        try:
            mlflow = tracking.setup(params)
            with mlflow.start_run(run_name=f"retrain-{args.model}"):
                mlflow.set_tags(tracking.common_tags({"stage": "retrain", "model": args.model}))
                mlflow.log_params({"n_feedback": len(fb), "epochs": rt["epochs"], "lr": rt["lr"], "replay": n_replay})
                mlflow.log_metrics({"champion_test_f1": champ["test"]["macro_f1"], "challenger_test_f1": chal["test"]["macro_f1"],
                                    "champion_holdout_acc": champ["hold"]["acc"], "challenger_holdout_acc": chal["hold"]["acc"],
                                    "promote": float(promote)})
                result["registered_version"] = tracking.register_model(challenger, img_size, rt["registered_model"], "challenger")
        except Exception as e:  # noqa: BLE001
            print(f"MLflow logging skipped: {e}")

    ensure_dir(params["train"]["reports_dir"])
    Path(params["train"]["reports_dir"], "retrain_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("\nPROMOTE" if promote else "\nKEEP CHAMPION", "-> python -m agricare.mlops.promote" + ("" if promote else " --force (not recommended)"))
    return result


if __name__ == "__main__":
    main()
