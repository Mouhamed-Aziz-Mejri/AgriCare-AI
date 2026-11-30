"""Creates a tiny fake dataset to smoke-test the pipeline (NOT for real training)."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
rng = np.random.default_rng(0)
for ci, cls in enumerate(["Tomato___Early_blight", "Tomato___healthy", "Potato___Late_blight"]):
    (root / cls).mkdir(parents=True, exist_ok=True)
    base = np.zeros(3); base[ci] = 180
    for i in range(24):
        arr = np.clip(rng.normal(base + 40, 30, (96, 96, 3)), 0, 255).astype("uint8")
        Image.fromarray(arr).save(root / cls / f"{i}.jpg")
(root / "Tomato___healthy" / "broken.jpg").write_bytes(b"not an image")
print("synthetic data at", root)
