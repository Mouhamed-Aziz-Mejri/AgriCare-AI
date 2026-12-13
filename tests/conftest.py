import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def leaf_image():
    """Synthetic textured 'leaf' (green, sharp, medium brightness)."""
    rng = np.random.default_rng(0)
    arr = np.zeros((256, 256, 3), dtype=np.float32)
    arr[..., 0] = 60 + rng.normal(0, 25, (256, 256))
    arr[..., 1] = 140 + rng.normal(0, 25, (256, 256))
    arr[..., 2] = 50 + rng.normal(0, 25, (256, 256))
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


@pytest.fixture
def png_bytes():
    return _png


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    """Randomly initialised 3-class ResNet18 checkpoint so API tests need no real training."""
    torch = pytest.importorskip("torch")
    from agricare.models import build_model

    model = build_model("resnet18", 3, pretrained=False)
    path = tmp_path_factory.mktemp("ckpt") / "best.pt"
    torch.save({"model_name": "resnet18", "state_dict": model.state_dict(),
                "class_names": ["Tomato___Early_blight", "Tomato___healthy", "Potato___Late_blight"],
                "img_size": 224, "val_macro_f1": 0.0, "epoch": 0}, path)
    return str(path)


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    """Every test runs in its own temp folder, so logs/, data/feedback/ ... never pollute the project."""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGRICARE_PARAMS", str(root / "params.yaml"))
