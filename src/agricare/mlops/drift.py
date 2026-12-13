"""Data / prediction drift report: reference (validation split) vs recent production traffic.

Monitored features: image quality (blur, brightness, leaf_ratio, width, height), model confidence, predicted-class mix.
Tests: PSI (alert at >= psi_alert) and a Kolmogorov-Smirnov test. Writes reports/drift_report.{json,html}, logs to MLflow
(experiment agricare-monitoring) and, if EvidentlyAI is installed, also writes reports/evidently_drift_report.html.

    python -m agricare.mlops.drift
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from agricare.config import load_params
from agricare.mlops import store

NUMERIC = ["blur", "brightness", "leaf_ratio", "width", "height", "confidence"]
EPS = 1e-4


def psi_numeric(ref, cur, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                                  # (almost) constant feature
        return 0.0 if np.allclose(np.mean(ref), np.mean(cur)) else 1.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + EPS
    c = np.histogram(cur, edges)[0] / len(cur) + EPS
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur) -> float:
    cats = sorted(set(ref) | set(cur))
    r = np.array([np.mean(np.asarray(ref) == k) for k in cats]) + EPS
    c = np.array([np.mean(np.asarray(cur) == k) for k in cats]) + EPS
    return float(np.sum((c - r) * np.log(c / r)))


def current_frame() -> pd.DataFrame:
    rows = []
    for p in store.load_predictions():
        q = p.get("quality") or {}
        if not q:
            continue
        rows.append({**{k: q.get(k) for k in ("blur", "brightness", "leaf_ratio", "width", "height")},
                     "confidence": p.get("confidence"), "pred_class": p.get("class"), "status": p.get("status")})
    return pd.DataFrame(rows)


def evidently_html(ref: pd.DataFrame, cur: pd.DataFrame, path: Path) -> bool:
    cols = [c for c in NUMERIC + ["pred_class"] if c in ref and c in cur and cur[c].notna().any()]
    try:
        try:                                            # new API (evidently >= 0.7)
            from evidently import Report
            from evidently.presets import DataDriftPreset
            Report([DataDriftPreset()]).run(cur[cols], ref[cols]).save_html(str(path))
        except ImportError:                             # legacy API
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report
            rep = Report(metrics=[DataDriftPreset()])
            rep.run(reference_data=ref[cols], current_data=cur[cols])
            rep.save_html(str(path))
        return True
    except Exception as e:  # noqa: BLE001
        print(f"(Evidently report skipped: {type(e).__name__}: {str(e)[:120]})")
        return False


def build_report(params: dict) -> dict:
    mon = params["monitoring"]
    ref_path = Path(mon["reference_csv"])
    if not ref_path.exists():
        raise SystemExit(f"Reference not found: {ref_path}\nBuild it first:  python -m agricare.mlops.reference")
    ref, cur = pd.read_csv(ref_path), current_frame()
    out = {"n_reference": int(len(ref)), "n_current": int(len(cur)), "features": {}, "alert": False, "status": "ok"}
    if len(cur) < mon["min_current_rows"]:
        out["status"] = "insufficient_data"
        out["message"] = f"{len(cur)} production predictions with image metrics; need {mon['min_current_rows']}."
        return out, ref, cur

    for col in NUMERIC:
        if col not in ref or not cur[col].notna().any() or not ref[col].notna().any():
            continue
        r, c = ref[col].dropna().to_numpy(), cur[col].dropna().to_numpy()
        ks = ks_2samp(r, c)
        psi = psi_numeric(r, c)
        out["features"][col] = {"psi": round(psi, 4), "ks_stat": round(float(ks.statistic), 4), "ks_p": float(ks.pvalue),
                                "ref_mean": round(float(r.mean()), 3), "cur_mean": round(float(c.mean()), 3),
                                "drift": bool(psi >= mon["psi_alert"])}
    if "pred_class" in ref and ref["pred_class"].notna().any() and cur["pred_class"].notna().any():
        psi = psi_categorical(ref["pred_class"].dropna().tolist(), cur["pred_class"].dropna().tolist())
        out["features"]["pred_class"] = {"psi": round(psi, 4), "drift": bool(psi >= mon["psi_alert"])}

    drifted = [k for k, v in out["features"].items() if v["drift"]]
    out["drifted_features"] = drifted
    out["drift_share"] = round(len(drifted) / max(1, len(out["features"])), 3)
    out["alert"] = out["drift_share"] >= mon["drift_share_alert"]
    thr = params["inference"]["confidence_ok"]
    out["uncertain_rate_current"] = round(float((cur["status"] != "ok").mean()), 4)
    if "confidence" in ref:
        out["uncertain_rate_reference"] = round(float((ref["confidence"] < thr).mean()), 4)
    return out, ref, cur


def html_report(rep: dict, ref: pd.DataFrame, cur: pd.DataFrame, path: Path) -> None:
    import plotly.graph_objects as go
    import plotly.io as pio

    rows = "".join(
        f"<tr class='{'bad' if v['drift'] else 'ok'}'><td>{k}</td><td>{v['psi']}</td><td>{v.get('ks_stat', '')}</td>"
        f"<td>{v.get('ref_mean', '')}</td><td>{v.get('cur_mean', '')}</td><td>{'DRIFT' if v['drift'] else 'ok'}</td></tr>"
        for k, v in rep.get("features", {}).items())
    figs = []
    for col in [c for c in NUMERIC if c in rep.get("features", {})]:
        f = go.Figure()
        f.add_histogram(x=ref[col], name="reference", opacity=.6, histnorm="probability")
        f.add_histogram(x=cur[col], name="production", opacity=.6, histnorm="probability")
        f.update_layout(barmode="overlay", title=f"{col}  (PSI {rep['features'][col]['psi']})", height=300, margin=dict(t=40, b=30))
        figs.append(pio.to_html(f, include_plotlyjs="cdn" if not figs else False, full_html=False))
    banner = ("ALERT - significant drift" if rep.get("alert") else "No significant drift") if rep["status"] == "ok" else rep.get("message", "")
    html = f"""<!doctype html><meta charset="utf-8"><title>AgriCare drift report</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#17261c}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ccd;padding:.4rem .6rem;text-align:left}}
.bad{{background:#f8e3de}}.banner{{padding:1rem;border-radius:8px;background:{'#f8e3de' if rep.get('alert') else '#e1f0dd'};font-weight:600}}</style>
<h1>Drift report</h1><p class="banner">{banner}</p>
<p>reference rows: {rep['n_reference']} | production rows: {rep['n_current']} | drift share: {rep.get('drift_share', '-')}
| uncertain rate (production / reference): {rep.get('uncertain_rate_current', '-')} / {rep.get('uncertain_rate_reference', '-')}</p>
<table><tr><th>feature</th><th>PSI</th><th>KS</th><th>ref mean</th><th>prod mean</th><th></th></tr>{rows}</table>
<p><small>PSI &lt; 0.1 stable, 0.1-0.2 moderate, &ge; 0.2 significant. PlantVillage is lab imagery: field photos are expected to drift.</small></p>
{''.join(figs)}"""
    path.write_text(html, encoding="utf-8")


def main():
    params = load_params()
    rep, ref, cur = build_report(params)
    reports = Path(params["train"]["reports_dir"]); reports.mkdir(parents=True, exist_ok=True)
    (reports / "drift_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    html_report(rep, ref, cur, reports / "drift_report.html")
    if rep["status"] == "ok":
        evidently_html(ref, cur, reports / "evidently_drift_report.html")
        if params["mlflow"]["enabled"]:
            try:
                from agricare.mlops import tracking
                mlflow = tracking.setup(params, params["monitoring"]["experiment"])
                with mlflow.start_run(run_name="drift"):
                    mlflow.set_tags(tracking.common_tags())
                    mlflow.log_metrics({**{f"psi_{k}": v["psi"] for k, v in rep["features"].items()},
                                        "drift_share": rep["drift_share"], "n_current": rep["n_current"],
                                        "uncertain_rate": rep["uncertain_rate_current"]})
                    mlflow.log_artifact(str(reports / "drift_report.html"))
                    mlflow.log_artifact(str(reports / "drift_report.json"))
            except Exception as e:  # noqa: BLE001
                print(f"MLflow logging skipped: {e}")
    print(json.dumps({k: v for k, v in rep.items() if k != "features"}, indent=2))
    print("report ->", reports / "drift_report.html")


if __name__ == "__main__":
    main()
