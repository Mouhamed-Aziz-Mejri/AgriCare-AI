"""API tests (Day 14). Require torch + fastapi; use a random tiny checkpoint."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client(tiny_checkpoint, monkeypatch):
    monkeypatch.setenv("AGRICARE_CHECKPOINT", tiny_checkpoint)
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def test_health_and_classes(client):
    assert client.get("/health").json()["num_classes"] == 3
    assert len(client.get("/classes").json()) == 3


def test_predict_valid_leaf(client, leaf_image, png_bytes):
    r = client.post("/predict?lang=ar", files={"file": ("leaf.png", png_bytes(leaf_image), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"ok", "low_confidence", "unknown"}
    assert body["images"]["overlay_image"].startswith("data:image/jpeg;base64,")
    assert 0 <= body["prediction"]["confidence"] <= 1
    assert body["disclaimer"]


def test_predict_blurry_is_rejected(client, leaf_image, png_bytes):
    from PIL import ImageFilter
    blurry = leaf_image.filter(ImageFilter.GaussianBlur(10))
    body = client.post("/predict", files={"file": ("b.png", png_bytes(blurry), "image/png")}).json()
    assert body["status"] == "invalid_image" and body["prediction"] is None


def test_predict_not_an_image(client):
    r = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_metrics_endpoint(client, leaf_image, png_bytes):
    client.post("/predict", files={"file": ("leaf.png", png_bytes(leaf_image), "image/png")})
    text = client.get("/metrics").text
    assert 'agricare_http_requests_total{method="POST",path="/predict"' in text
    assert "agricare_predictions_total" in text
    assert "agricare_model_info" in text
    assert "agricare_process_memory_bytes" in text
