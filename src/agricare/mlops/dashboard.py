"""Operations dashboard (Plotly): volume, outcome mix, confidence, classes, latency, farmer feedback accuracy.

    python -m agricare.mlops.dashboard      ->  reports/dashboard.html
"""
from collections import Counter
from pathlib import Path

import numpy as np

from agricare.config import load_params
from agricare.mlops import store


def summary() -> dict:
    preds, fb = store.load_predictions(), store.load_feedback()
    status = Counter(p.get("status") for p in preds)
    conf = [p["confidence"] for p in preds if p.get("confidence") is not None]
    lat = [p["latency_ms"] for p in preds if p.get("latency_ms") is not None]
    farmer = [f for f in fb if f.get("source") == "farmer"]
    correct = sum(1 for f in farmer if f.get("verdict") == "correct")
    return {
        "total_predictions": len(preds),
        "status": dict(status),
        "uncertain_rate": round(sum(v for k, v in status.items() if k in ("low_confidence", "unknown")) / max(1, len(preds)), 4),
        "rejected_photo_rate": round(status.get("invalid_image", 0) / max(1, len(preds)), 4),
        "mean_confidence": round(float(np.mean(conf)), 4) if conf else None,
        "latency_ms_p50": int(np.percentile(lat, 50)) if lat else None,
        "latency_ms_p90": int(np.percentile(lat, 90)) if lat else None,
        "feedback_total": len(fb),
        "farmer_feedback_accuracy": round(correct / len(farmer), 4) if farmer else None,
        "pending_expert_review": len(store.pending_review()),
        "labeled_feedback_images": len({f["id"] for f in fb if f.get("image")}),
    }


def build_html() -> str:
    import plotly.graph_objects as go
    import plotly.io as pio

    preds = store.load_predictions()
    s = summary()
    figs = []
    if preds:
        days = Counter((p.get("ts") or "unknown")[:10] for p in preds)
        f = go.Figure(go.Bar(x=list(days), y=list(days.values()))); f.update_layout(title="Predictions per day", height=300)
        figs.append(f)
        f = go.Figure(go.Pie(labels=list(s["status"]), values=list(s["status"].values()), hole=.45)); f.update_layout(title="Outcome mix", height=300)
        figs.append(f)
        conf = [p["confidence"] for p in preds if p.get("confidence") is not None]
        if conf:
            f = go.Figure(go.Histogram(x=conf, nbinsx=20)); f.update_layout(title="Model confidence", height=300, xaxis_title="confidence")
            figs.append(f)
        cls = Counter(p["class"] for p in preds if p.get("class")).most_common(10)
        if cls:
            f = go.Figure(go.Bar(x=[c[1] for c in cls][::-1], y=[c[0] for c in cls][::-1], orientation="h"))
            f.update_layout(title="Most predicted classes", height=360, margin=dict(l=220)); figs.append(f)
        lat = [p["latency_ms"] for p in preds if p.get("latency_ms") is not None]
        if lat:
            f = go.Figure(go.Box(x=lat, name="latency")); f.update_layout(title="Latency (ms)", height=220); figs.append(f)
    body = "".join(pio.to_html(f, include_plotlyjs="cdn" if i == 0 else False, full_html=False) for i, f in enumerate(figs)) \
        or "<p>No predictions logged yet. Use the app, then regenerate.</p>"
    kpi = lambda label, v: f"<div class='k'><b>{v if v is not None else '-'}</b><span>{label}</span></div>"
    pct = lambda x: None if x is None else f"{x*100:.1f}%"
    kpis = "".join([kpi("predictions", s["total_predictions"]), kpi("uncertain", pct(s["uncertain_rate"])),
                    kpi("rejected photos", pct(s["rejected_photo_rate"])), kpi("mean confidence", s["mean_confidence"]),
                    kpi("latency p50 / p90 (ms)", f"{s['latency_ms_p50']} / {s['latency_ms_p90']}"),
                    kpi("farmer-confirmed accuracy", pct(s["farmer_feedback_accuracy"])),
                    kpi("waiting for expert", s["pending_expert_review"]), kpi("labelled photos", s["labeled_feedback_images"])])
    return f"""<!doctype html><meta charset="utf-8"><title>AgriCare dashboard</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17261c}}
.row{{display:flex;flex-wrap:wrap;gap:.8rem}}.k{{background:#eef2ec;border-radius:10px;padding:.8rem 1rem;min-width:150px}}
.k b{{display:block;font-size:1.5rem}}.k span{{font-size:.8rem;color:#4a5b50}}</style>
<h1>AgriCare AI – operations dashboard</h1><div class="row">{kpis}</div>{body}"""


def main():
    params = load_params()
    out = Path(params["train"]["reports_dir"]) / "dashboard.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_html(), encoding="utf-8")
    print("dashboard ->", out)


if __name__ == "__main__":
    main()
