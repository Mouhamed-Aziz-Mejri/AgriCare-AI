"""Checkpoints produced by the Colab notebook must load in the API and give Grad-CAM for every supported model."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
import torch.nn as nn  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from torchvision import models as tvm  # noqa: E402

CLASSES = ["Tomato___Early_blight", "Tomato___healthy", "Potato___Late_blight"]


def _colab_resnet(n):          # exactly how the Colab notebook builds it
    m = tvm.resnet18(weights=None)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n))
    return m


def _colab_mobilenet(n):
    m = tvm.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, n)
    return m


@pytest.mark.parametrize("name,builder", [("resnet18", _colab_resnet), ("mobilenet_v3_small", _colab_mobilenet)])
def test_colab_checkpoint_serves_prediction_and_gradcam(name, builder, tmp_path, monkeypatch, leaf_image, png_bytes):
    ckpt = tmp_path / "best.pt"
    torch.save({"model_name": name, "state_dict": builder(3).state_dict(), "class_names": CLASSES,
                "img_size": 192, "val_macro_f1": 0.99, "epoch": 6}, ckpt)
    monkeypatch.setenv("AGRICARE_CHECKPOINT", str(ckpt))
    from backend.app.main import app
    with TestClient(app) as client:
        assert client.get("/health").json()["model"] == name
        r = client.post("/predict?lang=fr", files={"file": ("leaf.png", png_bytes(leaf_image), "image/png")})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] in {"ok", "low_confidence", "unknown"}
        assert body["images"]["overlay_image"].startswith("data:image/jpeg;base64,")
        assert len(body["prediction"]["top_k"]) == 3
