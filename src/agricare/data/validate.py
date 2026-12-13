"""Day 1-2: dataset exploration + validation.

Checks: corrupted/unreadable files, invalid extensions, tiny images, exact duplicates
(by SHA1 hash), label/folder naming, class distribution.
Writes a clean manifest (path,label,sha1,width,height) and a JSON report.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from agricare.config import load_params, ensure_dir

EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _subdirs(p: Path):
    return [d for d in sorted(p.iterdir()) if d.is_dir() and not d.name.startswith(("__", "."))]


def resolve_root(base: Path) -> Path:
    """Zips often unpack into wrapper folders (e.g. dataset/dataset_name/<classes>).
    Descend while there is exactly one sub-folder and that sub-folder itself contains folders."""
    root = base
    while True:
        subs = _subdirs(root)
        if len(subs) == 1 and _subdirs(subs[0]):
            root = subs[0]
        else:
            return root


def scan(raw_dir: str, exclude: list, min_side: int):
    base = Path(raw_dir)
    if not base.exists():
        raise FileNotFoundError(f"{base} not found. Put the dataset there (one folder per class).")
    raw = resolve_root(base)
    if raw != base:
        print(f"Dataset root detected: {raw}")
    classes = [d.name for d in _subdirs(raw) if d.name not in set(exclude)]
    if not classes:
        raise RuntimeError(f"No class folders found in {raw}")

    rows, corrupt, small, bad_ext, dups = [], [], [], [], []
    seen = {}
    for cls in classes:
        files = [p for p in sorted((raw / cls).rglob("*")) if p.is_file()]
        for p in tqdm(files, desc=cls, leave=False):
            rel = p.relative_to(base).as_posix()   # relative to the CONFIGURED raw_dir
            if p.suffix.lower() not in EXTS:
                bad_ext.append(rel)
                continue
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    w, h = im.size
            except Exception as e:  # noqa: BLE001
                corrupt.append({"file": rel, "error": str(e)[:100]})
                continue
            if min(w, h) < min_side:
                small.append({"file": rel, "size": [w, h]})
                continue
            digest = sha1_of(p)
            if digest in seen:
                dups.append({"file": rel, "duplicate_of": seen[digest]})
                continue
            seen[digest] = rel
            rows.append({"path": rel, "label": cls, "sha1": digest, "width": w, "height": h})
    return classes, pd.DataFrame(rows), corrupt, small, bad_ext, dups


def main():
    params = load_params()
    d = params["data"]
    classes, df, corrupt, small, bad_ext, dups = scan(
        d["raw_dir"], d["exclude_classes"], d["min_image_side"]
    )
    counts = Counter(df["label"])
    odd_names = [c for c in classes if "___" not in c]  # PlantVillage naming: Plant___Condition

    report = {
        "num_classes": len(classes),
        "num_valid_images": int(len(df)),
        "num_corrupt": len(corrupt),
        "num_too_small": len(small),
        "num_invalid_extension": len(bad_ext),
        "num_exact_duplicates_removed": len(dups),
        "class_counts": dict(sorted(counts.items())),
        "imbalance_ratio_max_over_min": round(max(counts.values()) / max(1, min(counts.values())), 2),
        "unexpected_class_names": odd_names,
        "image_size_summary": {
            "min_width": int(df["width"].min()), "max_width": int(df["width"].max()),
            "min_height": int(df["height"].min()), "max_height": int(df["height"].max()),
        },
        "corrupt_examples": corrupt[:10],
        "duplicate_examples": dups[:10],
    }

    out = ensure_dir(d["processed_dir"])
    df.to_csv(out / "manifest.csv", index=False)
    reports = ensure_dir(params["train"]["reports_dir"])
    with open(reports / "data_validation.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"Classes: {report['num_classes']} | valid images: {report['num_valid_images']}")
    print(f"Corrupt: {len(corrupt)} | too small: {len(small)} | duplicates removed: {len(dups)}")
    print(f"Imbalance ratio (max/min): {report['imbalance_ratio_max_over_min']}")
    if odd_names:
        print(f"WARNING unexpected class names: {odd_names}")


if __name__ == "__main__":
    main()
