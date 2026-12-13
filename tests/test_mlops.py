"""MLOps loop: feedback store, feedback API, drift (PSI), dashboard, review queue."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from agricare.config import load_params
from agricare.mlops import store
from agricare.mlops.drift import build_report, psi_categorical, psi_numeric
from agricare.mlops.dashboard import build_html, summary

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Tomato___Early_blight", "Tomato___healthy", "Potato___Late_blight"]


def test_psi_numeric_and_categorical():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 2000)
    assert psi_numeric(a, rng.normal(0, 1, 2000)) < 0.1          # same distribution
    assert psi_numeric(a, rng.normal(2, 1, 2000)) > 0.2          # shifted
    assert psi_categorical(["a"] * 50 + ["b"] * 50, ["a"] * 50 + ["b"] * 50) < 0.01
    assert psi_categorical(["a"] * 90 + ["b"] * 10, ["a"] * 10 + ["b"] * 90) > 0.2


def _img(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((32, 32, 3), dtype="uint8")).save(path)
    return Path(path).as_posix()


def test_labeled_feedback_rules():
    store.add_feedback({"id": "a", "source": "farmer", "verdict": "correct", "predicted_class": CLASSES[0], "image": _img("data/feedback/images/a.jpg")})
    store.add_feedback({"id": "b", "source": "farmer", "verdict": "incorrect", "correct_class": CLASSES[1], "image": _img("data/feedback/images/b.jpg")})
    store.add_feedback({"id": "c", "source": "farmer", "verdict": "incorrect", "correct_class": store.UNKNOWN, "image": _img("data/feedback/images/c.jpg")})
    store.add_feedback({"id": "d", "source": "farmer", "verdict": "correct", "predicted_class": CLASSES[0], "image": None})
    # an expert label overrides the farmer's for the same photo, and a later farmer entry cannot undo it
    store.add_feedback({"id": "b", "source": "expert", "verdict": "incorrect", "correct_class": CLASSES[2], "image": "data/feedback/images/b.jpg"})
    store.add_feedback({"id": "b", "source": "farmer", "verdict": "incorrect", "correct_class": CLASSES[0], "image": "data/feedback/images/b.jpg"})
    got = {f["id"]: f for f in store.labeled_feedback(CLASSES)}
    assert set(got) == {"a", "b"}                      # unknown label and image-less feedback excluded
    assert got["a"]["label"] == CLASSES[0]
    assert got["b"]["label"] == CLASSES[2] and got["b"]["source"] == "expert"


def test_read_jsonl_tolerates_partial_line():
    store.LOG.parent.mkdir(parents=True, exist_ok=True)
    store.LOG.write_text('{"id": "1"}\n{"id": "2"\n{"id": "3"}\n')
    assert [r["id"] for r in store.load_predictions()] == ["1", "3"]


@pytest.fixture
def client(tiny_checkpoint, monkeypatch):
    pytest.importorskip("torch"); pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    monkeypatch.setenv("AGRICARE_CHECKPOINT", tiny_checkpoint)
    from backend.app.main import app
    with TestClient(app) as c:
        yield c


def test_feedback_flow_and_review_queue(client, leaf_image, png_bytes):
    files = lambda: {"file": ("x.png", png_bytes(leaf_image), "image/png")}
    r = client.post("/predict?lang=fr", files=files()).json()
    pid = r["prediction_id"]
    assert pid and r["status"] in {"ok", "low_confidence", "unknown"}
    assert len(store.load_predictions()) == 1

    # same photo re-requested (language switch): same id, nothing logged again
    r2 = client.post(f"/predict?lang=ar&repeat_of={pid}", files=files()).json()
    assert r2["prediction_id"] == pid and len(store.load_predictions()) == 1

    ok = client.post("/feedback", data={"prediction_id": pid, "verdict": "incorrect", "correct_class": CLASSES[1]}, files=files())
    assert ok.status_code == 200 and ok.json()["image_saved"] and (store.FB_IMAGES / f"{pid}.jpg").exists()
    assert client.post("/feedback", data={"prediction_id": pid, "verdict": "incorrect", "correct_class": "Nope"}).status_code == 400
    assert client.post("/feedback", data={"prediction_id": pid, "verdict": "maybe"}).status_code == 400
    assert client.post("/feedback", data={"prediction_id": "unknown-id", "verdict": "correct"}).status_code == 404
    assert [f["id"] for f in store.labeled_feedback(CLASSES)] == [pid]

    s = client.get("/monitoring/summary").json()
    assert s["total_predictions"] == 1 and s["labeled_feedback_images"] == 1


def test_uncertain_photo_is_queued_for_expert(client, leaf_image, png_bytes):
    r = client.post("/predict", files={"file": ("x.png", png_bytes(leaf_image), "image/png")}).json()
    if r["status"] in ("low_confidence", "unknown"):          # a random model is almost always unsure
        assert [p["id"] for p in store.pending_review()] == [r["prediction_id"]]
        client.post("/feedback", data={"prediction_id": r["prediction_id"], "verdict": "incorrect", "correct_class": store.UNKNOWN})
        assert store.pending_review() == []                  # labelled -> leaves the queue


def _log_predictions(n, blur_mean):
    rng = np.random.default_rng(1)
    for i in range(n):
        store.append_jsonl(store.LOG, {"id": str(i), "status": "ok", "class": CLASSES[i % 3], "confidence": float(rng.uniform(.8, 1)),
                                       "latency_ms": 50, "quality": {"blur": float(rng.normal(blur_mean, 20)), "brightness": float(rng.normal(120, 10)),
                                                                     "leaf_ratio": 0.5, "width": 256, "height": 256}})


def _reference(path):
    rng = np.random.default_rng(0)
    n = 300
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"blur": rng.normal(300, 20, n), "brightness": rng.normal(120, 10, n), "leaf_ratio": 0.5, "width": 256, "height": 256,
                  "confidence": rng.uniform(.8, 1, n), "pred_class": [CLASSES[i % 3] for i in range(n)]}).to_csv(path, index=False)


def test_drift_detected_and_not_detected():
    params = load_params(ROOT / "params.yaml")
    params["monitoring"]["reference_csv"] = "data/monitoring/reference.csv"
    _reference(params["monitoring"]["reference_csv"])

    rep, _, _ = build_report(params)
    assert rep["status"] == "insufficient_data"              # no production data yet

    _log_predictions(60, blur_mean=300)                       # same as reference
    rep, _, _ = build_report(params)
    assert rep["status"] == "ok" and not rep["features"]["blur"]["drift"] and not rep["alert"]

    store.LOG.unlink()
    _log_predictions(60, blur_mean=40)                        # much blurrier photos in production
    rep, _, _ = build_report(params)
    assert rep["features"]["blur"]["drift"] and "blur" in rep["drifted_features"]


def test_dashboard_html_and_summary():
    assert "No predictions logged yet" in build_html()
    _log_predictions(5, 300)
    s = summary()
    assert s["total_predictions"] == 5 and s["latency_ms_p50"] == 50
    assert "operations dashboard" in build_html()


def test_new_params_are_valid():
    p = load_params(ROOT / "params.yaml")
    assert p["retrain"]["min_feedback"] > 0 and 0 < p["monitoring"]["psi_alert"] < 1
