"""Build the monitoring REFERENCE: what 'normal' looks like on the validation split.
Columns: blur, brightness, leaf_ratio, width, height (image quality) + confidence, pred_class (model behaviour).

    python -m agricare.mlops.reference            # ~1000 validation images
    python -m agricare.mlops.reference --n 500 --no-model

Expect drift once farmers send real field photos: PlantVillage is lab imagery (that is the point of monitoring).
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

from agricare.config import load_params
from agricare.inference.validation import compute_quality_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--no-model", action="store_true", help="only image-quality columns (no confidence / class)")
    args = ap.parse_args()

    params = load_params()
    d = params["data"]
    val = pd.read_csv(Path(d["splits_dir"]) / "val.csv")
    val = val.sample(min(args.n, len(val)), random_state=params["seed"])

    predictor = None
    ckpt = Path(params["inference"]["checkpoint"])
    if not args.no_model and ckpt.exists():
        from agricare.inference.predictor import Predictor
        predictor = Predictor(str(ckpt))

    rows = []
    for rel in tqdm(val["path"], desc="reference"):
        img = Image.open(Path(d["raw_dir"]) / rel).convert("RGB")
        row = compute_quality_metrics(img)
        if predictor:
            r = predictor.predict(img, explain=False)
            row.update({"confidence": r["confidence"], "pred_class": r["class_name"]})
        rows.append(row)

    out = Path(params["monitoring"]["reference_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"reference saved: {out} ({len(rows)} rows, model columns: {predictor is not None})")


if __name__ == "__main__":
    main()
