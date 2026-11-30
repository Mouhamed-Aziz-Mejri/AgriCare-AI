import numpy as np
from PIL import Image, ImageFilter

from agricare.inference.knowledge import get_info, get_message
from agricare.inference.labels import parse_class
from agricare.inference.validation import check_image_quality

CFG = {"min_side": 100, "blur_threshold": 15.0, "dark_threshold": 35,
       "bright_threshold": 235, "min_leaf_ratio": 0.12}


def test_good_leaf_passes(leaf_image):
    assert check_image_quality(leaf_image, CFG)["ok"]


def test_blurry_rejected(leaf_image):
    q = check_image_quality(leaf_image.filter(ImageFilter.GaussianBlur(8)), CFG)
    assert "blurry" in q["reasons"]


def test_dark_rejected(leaf_image):
    dark = Image.fromarray((np.asarray(leaf_image) * 0.1).astype("uint8"))
    assert "too_dark" in check_image_quality(dark, CFG)["reasons"]


def test_small_rejected(leaf_image):
    assert "too_small" in check_image_quality(leaf_image.resize((50, 50)), CFG)["reasons"]


def test_non_leaf_rejected():
    rng = np.random.default_rng(1)
    blue = np.zeros((256, 256, 3), dtype=np.float32)
    blue[..., 2] = 200 + rng.normal(0, 20, (256, 256))
    blue[..., 0] = 60 + rng.normal(0, 20, (256, 256))
    q = check_image_quality(Image.fromarray(np.clip(blue, 0, 255).astype("uint8")), CFG)
    assert "not_leaf" in q["reasons"]


def test_parse_class():
    assert parse_class("Tomato___Early_blight")["condition"] == "Early blight"
    assert parse_class("Apple___healthy")["healthy"]
    assert parse_class("Corn_(maize)___Common_rust_")["plant"] == "Corn (maize)"


def test_knowledge_all_languages():
    for lang in ("fr", "ar", "en"):
        assert get_info("Tomato___Early_blight", lang)["curated"]
        assert get_info("Apple___healthy", lang)["actions"]
        assert get_info("Grape___Black_rot", lang)["actions"]
        assert get_message("invalid", lang, "blurry")
    assert get_message("unknown", "xx")  # falls back to French
