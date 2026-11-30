"""Compute image-quality statistics on the validation split to help set thresholds in params.yaml.
NOTE: PlantVillage photos are clean; field photos will be worse. Re-calibrate with a few real
phone photos of leaves (good AND bad) before the demo.
Usage: python scripts/calibrate_thresholds.py [max_images]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from agricare.config import load_params
from agricare.inference.validation import compute_quality_metrics

params = load_params()
d = params["data"]
df = pd.read_csv(Path(d["splits_dir"]) / "val.csv")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
df = df.sample(min(n, len(df)), random_state=0)
rows = [compute_quality_metrics(Image.open(Path(d["raw_dir"]) / p).convert("RGB")) for p in df["path"]]
q = pd.DataFrame(rows)
print(q[["blur", "brightness", "leaf_ratio"]].describe(percentiles=[.01, .05, .5, .95, .99]).round(2))
print("\nSuggested starting points (half of the 1st percentile of clean images):")
print(f"  blur_threshold : {q['blur'].quantile(0.01) / 2:.1f}")
print(f"  dark_threshold : {q['brightness'].quantile(0.01) / 2:.0f}")
print(f"  min_leaf_ratio : {q['leaf_ratio'].quantile(0.01) / 2:.2f}")
