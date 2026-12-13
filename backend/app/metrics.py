"""Prometheus metrics for the AgriCare API.

System level : CPU / memory of the API process and of the machine (via psutil, works on Windows and Linux), request rate, latency, errors.
Model level  : predictions by outcome (ok / low_confidence / unknown / invalid_image), confidence distribution,
               model inference time, loaded model.
Scraped from GET /metrics (see monitoring/prometheus.yml).
"""
import time

from fastapi import FastAPI, Request, Response
from prometheus_client import (CONTENT_TYPE_LATEST, REGISTRY, Counter, Gauge, Histogram,
                               generate_latest)

try:
    import psutil
except ImportError:          # psutil is optional; process metrics still come from prometheus_client
    psutil = None
_PROC = psutil.Process() if psutil else None

HTTP_REQUESTS = Counter("agricare_http_requests_total", "HTTP requests", ["method", "path", "status"])
HTTP_LATENCY = Histogram("agricare_http_request_duration_seconds", "HTTP request latency in seconds", ["path"],
                         buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
PREDICTIONS = Counter("agricare_predictions_total", "Predictions by outcome", ["status"])
CONFIDENCE = Histogram("agricare_prediction_confidence", "Model confidence of the top class",
                       buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0))
INFERENCE = Histogram("agricare_inference_seconds", "Model inference time in seconds (without upload / validation)",
                      buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
MODEL_INFO = Gauge("agricare_model_info", "Currently loaded model (value is always 1)", ["model", "num_classes"])
PROC_CPU = Gauge("agricare_process_cpu_percent", "CPU used by the API process in percent of one core")
PROC_MEM = Gauge("agricare_process_memory_bytes", "Resident memory of the API process in bytes")
SYS_CPU = Gauge("agricare_system_cpu_percent", "Machine CPU utilisation in percent")
SYS_MEM = Gauge("agricare_system_memory_percent", "Machine memory utilisation in percent")


def record_prediction(status: str, confidence=None, inference_seconds=None):
    PREDICTIONS.labels(status=status).inc()
    if confidence is not None:
        CONFIDENCE.observe(confidence)
    if inference_seconds is not None:
        INFERENCE.observe(inference_seconds)


def set_model_info(model: str, num_classes: int):
    MODEL_INFO.clear()
    MODEL_INFO.labels(model=model, num_classes=str(num_classes)).set(1)


def _route_path(request: Request) -> str:
    """Route template (e.g. /predict) instead of the raw URL, to keep label cardinality low."""
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


def setup_metrics(app: FastAPI) -> None:
    @app.middleware("http")
    async def _track(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            path = _route_path(request)
            HTTP_REQUESTS.labels(request.method, path, str(status)).inc()
            HTTP_LATENCY.labels(path).observe(time.perf_counter() - t0)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        if psutil:
            PROC_CPU.set(_PROC.cpu_percent(interval=None))
            PROC_MEM.set(_PROC.memory_info().rss)
            SYS_CPU.set(psutil.cpu_percent(interval=None))
            SYS_MEM.set(psutil.virtual_memory().percent)
        return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)
