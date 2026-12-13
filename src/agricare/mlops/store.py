"""Single place that knows where prediction logs, feedback and the review queue live.

logs/predictions.jsonl         every prediction (no images)           -> monitoring
data/review_queue/<id>.jpg     uncertain / unknown photos (optional)  -> expert review
data/feedback/feedback.jsonl   farmer + expert labels                 -> retraining
data/feedback/images/<id>.jpg  photos that came with a label
All paths are relative to the project root (run commands from there).
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

LOG = Path("logs/predictions.jsonl")
FB_DIR = Path("data/feedback")
FB_FILE = FB_DIR / "feedback.jsonl"
FB_IMAGES = FB_DIR / "images"
REVIEW_DIR = Path("data/review_queue")
UNKNOWN = "__unknown__"          # "not a supported leaf / expert could not tell"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def append_jsonl(path: Path, entry: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue                      # tolerate a half-written line
    return rows


def save_image(img: Image.Image, path: Path, max_side: int = 640) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = img.convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(path, format="JPEG", quality=88)
    return path.as_posix()


def add_feedback(entry: dict) -> None:
    append_jsonl(FB_FILE, {"ts": now(), **entry})


def load_predictions() -> list:
    return read_jsonl(LOG)


def load_feedback() -> list:
    return read_jsonl(FB_FILE)


def labeled_feedback(class_names: list) -> list:
    """Feedback usable as training data: [{id, path, label, source}].
    farmer 'correct'   -> label = predicted class
    farmer 'incorrect' -> label = the class the farmer chose (if valid)
    expert label       -> overrides farmer feedback for the same photo
    """
    best = {}
    for fb in load_feedback():
        img = fb.get("image")
        if not img or not Path(img).exists():
            continue
        if fb.get("verdict") == "correct":
            label = fb.get("predicted_class")
        else:
            label = fb.get("correct_class")
        if label not in class_names:
            continue
        cur = best.get(fb["id"])
        if cur and cur["source"] == "expert" and fb.get("source") != "expert":
            continue                      # an expert decision is never overwritten by a farmer
        best[fb["id"]] = {"id": fb["id"], "path": str(Path(img).resolve()), "label": label,
                          "source": fb.get("source", "farmer")}
    return list(best.values())


def pending_review() -> list:
    """Uncertain predictions with a saved photo that nobody has labelled yet (most uncertain first)."""
    done = {fb["id"] for fb in load_feedback()}
    items = [p for p in load_predictions()
             if p.get("status") in ("low_confidence", "unknown") and p.get("image")
             and Path(p["image"]).exists() and p["id"] not in done]
    return sorted(items, key=lambda p: p.get("confidence", 1.0))
