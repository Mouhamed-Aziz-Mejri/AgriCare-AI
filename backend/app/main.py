"""AgriCare AI – FastAPI backend (Day 9-10, 13).

Run from the project root:  uvicorn backend.app.main:app --reload
Docs:                       http://127.0.0.1:8000/docs
"""
import io
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from collections import OrderedDict
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from agricare.config import load_params
from agricare.inference.knowledge import get_info, get_message, norm_lang
from agricare.inference.labels import parse_class
from agricare.inference.predictor import Predictor
from agricare.inference.validation import check_image_quality
from agricare.mlops import store
from backend.app.metrics import record_prediction, set_model_info, setup_metrics

STATE = {}
RECENT = OrderedDict()          # prediction_id -> {class, confidence, status}  (last 1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    params = load_params(os.getenv("AGRICARE_PARAMS", "params.yaml"))
    cfg = params["inference"]
    ckpt = os.getenv("AGRICARE_CHECKPOINT", cfg["checkpoint"])
    STATE["cfg"] = cfg
    STATE["predictor"] = Predictor(ckpt)
    STATE["model_path"] = ckpt
    STATE["classes"] = set(STATE["predictor"].class_names)
    set_model_info(STATE["predictor"].model_name, len(STATE["predictor"].class_names))
    yield
    STATE.clear()


app = FastAPI(title="AgriCare AI", version="0.4.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("AGRICARE_CORS", "http://localhost:5173,http://localhost:3000").split(","),
    allow_methods=["*"], allow_headers=["*"],
)


setup_metrics(app)


def _log(entry: dict):
    if STATE["cfg"].get("log_predictions"):
        store.append_jsonl(store.LOG, entry)


def _remember(pid: str, **info):
    RECENT[pid] = info
    while len(RECENT) > 1000:
        RECENT.popitem(last=False)


@app.get("/health")
def health():
    p = STATE["predictor"]
    return {"status": "ok", "model": p.model_name, "num_classes": len(p.class_names),
            "val_macro_f1": p.val_macro_f1, "device": str(p.device)}


@app.get("/classes")
def classes():
    return [parse_class(c) for c in STATE["predictor"].class_names]


@app.post("/predict")
def predict(file: UploadFile = File(...), lang: str = Query("fr"), explain: bool = Query(True),
            repeat_of: Optional[str] = Query(None)):
    cfg, predictor, lang = STATE["cfg"], STATE["predictor"], norm_lang(lang)
    t0 = time.time()

    data = file.file.read(cfg["max_upload_mb"] * 1024 * 1024 + 1)
    if len(data) > cfg["max_upload_mb"] * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {cfg['max_upload_mb']} MB")
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a valid image")

    disclaimer = get_message("disclaimer", lang)
    # repeat_of = the same photo re-requested (e.g. language switch): same id, nothing is logged or saved again
    pid = repeat_of or store.new_id()
    log = (lambda entry: None) if repeat_of else _log
    base = {"prediction_id": pid, "lang": lang, "disclaimer": disclaimer, "model": predictor.model_name}

    # 1) image quality gate -------------------------------------------------
    quality = check_image_quality(img, cfg)
    if not quality["ok"]:
        if not repeat_of:
            record_prediction("invalid_image")
        log({"id": pid, "ts": store.now(), "status": "invalid_image", "model": predictor.model_name,
              "reasons": quality["reasons"], "quality": quality["metrics"]})
        return {**base, "status": "invalid_image", "quality": quality,
                "message": " ".join(get_message("invalid", lang, r) for r in quality["reasons"]),
                "prediction": None, "info": None}

    # 2) model prediction + Grad-CAM ---------------------------------------
    t_inf = time.perf_counter()
    r = predictor.predict(img, explain=explain)
    inference_s = time.perf_counter() - t_inf
    conf = r["confidence"]
    if conf >= cfg["confidence_ok"]:
        status, message = "ok", None
    elif conf >= cfg["confidence_low"]:
        status, message = "low_confidence", get_message("low_confidence", lang)
    else:
        status, message = "unknown", get_message("unknown", lang)

    images = {k: r[k] for k in ("original_image", "heatmap_image", "overlay_image") if k in r}
    prediction = {**parse_class(r["class_name"]), "confidence": conf, "top_k": r["top_k"]}
    info = None
    if status != "unknown":                       # never present a diagnosis for 'unknown'
        info = get_info(r["class_name"], lang)
    else:
        prediction = {"class_name": None, "confidence": conf, "top_k": r["top_k"]}

    image_path = None
    if status in ("low_confidence", "unknown") and cfg.get("save_uncertain_images") and not repeat_of:
        image_path = store.save_image(img, store.REVIEW_DIR / f"{pid}.jpg")     # for expert review
    if not repeat_of:
        record_prediction(status, conf, inference_s)
        _remember(pid, predicted_class=r["class_name"], confidence=conf, status=status)
    log({"id": pid, "ts": store.now(), "status": status, "model": predictor.model_name, "class": r["class_name"],
          "confidence": round(conf, 4), "entropy": round(r["entropy"], 4),
          "top_k": [[t["class_name"], round(t["confidence"], 4)] for t in r["top_k"]],
          "quality": quality["metrics"], "latency_ms": int((time.time() - t0) * 1000), "image": image_path})
    return {**base, "status": status, "message": message, "quality": quality,
            "prediction": prediction, "info": info, "images": images,
            "latency_ms": int((time.time() - t0) * 1000)}


def _find_prediction(pid: str):
    if pid in RECENT:
        return RECENT[pid]
    for p in reversed(store.load_predictions()):          # server restarted: fall back to the log
        if p.get("id") == pid:
            return {"predicted_class": p.get("class"), "confidence": p.get("confidence"), "status": p.get("status")}
    return None


@app.post("/feedback")
def feedback(prediction_id: str = Form(...), verdict: str = Form(...), correct_class: Optional[str] = Form(None),
             file: Optional[UploadFile] = File(None)):
    """Farmer feedback on a result. verdict = correct | incorrect. For 'incorrect', correct_class is the right class
    (or '__unknown__' if the farmer is not sure). The photo is stored only if it is sent along (consent shown in the UI)."""
    if verdict not in ("correct", "incorrect"):
        raise HTTPException(400, "verdict must be 'correct' or 'incorrect'")
    pred = _find_prediction(prediction_id)
    if pred is None:
        raise HTTPException(404, "Unknown prediction_id")
    if verdict == "incorrect" and correct_class not in STATE["classes"] | {store.UNKNOWN}:
        raise HTTPException(400, "correct_class must be a known class or '__unknown__'")

    image_path = None
    if file is not None:
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(file.file.read(STATE["cfg"]["max_upload_mb"] * 1024 * 1024)))).convert("RGB")
            image_path = store.save_image(img, store.FB_IMAGES / f"{prediction_id}.jpg")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "File is not a valid image")
    store.add_feedback({"id": prediction_id, "source": "farmer", "verdict": verdict,
                        "predicted_class": pred["predicted_class"], "confidence": pred["confidence"],
                        "correct_class": correct_class if verdict == "incorrect" else None, "image": image_path})
    return {"ok": True, "image_saved": image_path is not None}


@app.get("/monitoring/summary")
def monitoring_summary():
    from agricare.mlops.dashboard import summary
    return summary()
