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

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from agricare.config import load_params
from agricare.inference.knowledge import get_info, get_message, norm_lang
from agricare.inference.labels import parse_class
from agricare.inference.predictor import Predictor
from agricare.inference.validation import check_image_quality

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    params = load_params(os.getenv("AGRICARE_PARAMS", "params.yaml"))
    cfg = params["inference"]
    ckpt = os.getenv("AGRICARE_CHECKPOINT", cfg["checkpoint"])
    STATE["cfg"] = cfg
    STATE["predictor"] = Predictor(ckpt)
    STATE["model_path"] = ckpt
    yield
    STATE.clear()


app = FastAPI(title="AgriCare AI", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("AGRICARE_CORS", "http://localhost:5173,http://localhost:3000").split(","),
    allow_methods=["*"], allow_headers=["*"],
)


def _log(entry: dict):
    if not STATE["cfg"].get("log_predictions"):
        return
    path = Path("logs/predictions.jsonl")
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.get("/health")
def health():
    p = STATE["predictor"]
    return {"status": "ok", "model": p.model_name, "num_classes": len(p.class_names),
            "val_macro_f1": p.val_macro_f1, "device": str(p.device)}


@app.get("/classes")
def classes():
    return [parse_class(c) for c in STATE["predictor"].class_names]


@app.post("/predict")
def predict(file: UploadFile = File(...), lang: str = Query("fr"), explain: bool = Query(True)):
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
    base = {"lang": lang, "disclaimer": disclaimer, "model": predictor.model_name}

    # 1) image quality gate -------------------------------------------------
    quality = check_image_quality(img, cfg)
    if not quality["ok"]:
        _log({"ts": datetime.now(timezone.utc).isoformat(), "status": "invalid_image",
              "reasons": quality["reasons"], "quality": quality["metrics"]})
        return {**base, "status": "invalid_image", "quality": quality,
                "message": " ".join(get_message("invalid", lang, r) for r in quality["reasons"]),
                "prediction": None, "info": None}

    # 2) model prediction + Grad-CAM ---------------------------------------
    r = predictor.predict(img, explain=explain)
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

    _log({"ts": datetime.now(timezone.utc).isoformat(), "status": status, "class": r["class_name"],
          "confidence": round(conf, 4), "entropy": round(r["entropy"], 4),
          "quality": quality["metrics"], "latency_ms": int((time.time() - t0) * 1000)})
    return {**base, "status": status, "message": message, "quality": quality,
            "prediction": prediction, "info": info, "images": images,
            "latency_ms": int((time.time() - t0) * 1000)}
