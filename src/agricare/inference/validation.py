"""Day 13: image quality validation (blur, brightness, size, 'looks like a leaf?').

These are cheap heuristics, NOT a guarantee. Thresholds live in params.yaml and should be
calibrated with scripts/calibrate_thresholds.py. Reasons are stable codes so that the
frontend can translate them (fr / ar).
"""
import numpy as np
from PIL import Image


def blur_score(img: Image.Image) -> float:
    """Variance of the Laplacian on a 256px grayscale copy (higher = sharper)."""
    g = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def brightness(img: Image.Image) -> float:
    return float(np.asarray(img.convert("L"), dtype=np.float32).mean())


def leaf_ratio(img: Image.Image) -> float:
    """Fraction of pixels with leaf-like colour (green/yellow/brown hues, some saturation)."""
    hsv = np.asarray(img.resize((128, 128)).convert("HSV"), dtype=np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]   # PIL scale: 0-255
    mask = (h >= 7) & (h <= 120) & (s >= 35) & (v >= 35)   # ~10°-170° hue
    return float(mask.mean())


def compute_quality_metrics(img: Image.Image) -> dict:
    return {
        "width": img.width, "height": img.height,
        "blur": round(blur_score(img), 2),
        "brightness": round(brightness(img), 1),
        "leaf_ratio": round(leaf_ratio(img), 3),
    }


def check_image_quality(img: Image.Image, cfg: dict) -> dict:
    m = compute_quality_metrics(img)
    reasons = []
    if min(m["width"], m["height"]) < cfg["min_side"]:
        reasons.append("too_small")
    if m["blur"] < cfg["blur_threshold"]:
        reasons.append("blurry")
    if m["brightness"] < cfg["dark_threshold"]:
        reasons.append("too_dark")
    elif m["brightness"] > cfg["bright_threshold"]:
        reasons.append("too_bright")
    if m["leaf_ratio"] < cfg["min_leaf_ratio"]:
        reasons.append("not_leaf")
    return {"ok": not reasons, "reasons": reasons, "metrics": m}
