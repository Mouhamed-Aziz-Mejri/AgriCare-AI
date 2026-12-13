"""Day 3: stratified train/val/test split + leakage check."""
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from agricare.config import load_params, ensure_dir


def main():
    params = load_params()
    d, seed = params["data"], params["seed"]
    df = pd.read_csv(f"{d['processed_dir']}/manifest.csv")
    s = d["split"]

    train, rest = train_test_split(
        df, test_size=1 - s["train"], stratify=df["label"], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=s["test"] / (s["val"] + s["test"]), stratify=rest["label"], random_state=seed
    )

    # --- Dataset validation: no leakage between splits ---
    for a, b, name in [(train, val, "train/val"), (train, test, "train/test"), (val, test, "val/test")]:
        assert not set(a["path"]) & set(b["path"]), f"path overlap in {name}"
        assert not set(a["sha1"]) & set(b["sha1"]), f"identical image content in {name}"

    out = ensure_dir(d["splits_dir"])
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["path", "label"]].to_csv(out / f"{name}.csv", index=False)

    classes = sorted(df["label"].unique())
    with open(out / "classes.json", "w") as f:
        json.dump(classes, f, indent=2)

    summary = {n: int(len(p)) for n, p in [("train", train), ("val", val), ("test", test)]}
    summary["num_classes"] = len(classes)
    with open(f"{params['train']['reports_dir']}/split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Split sizes:", summary, "| leakage check passed")
    print("NOTE: PlantVillage has several photos of the same physical leaf; "
          "near-duplicates across splits can still inflate test accuracy.")


if __name__ == "__main__":
    main()
