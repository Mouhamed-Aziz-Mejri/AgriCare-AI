"""Weekly MLOps loop for AgriCare AI.

    drift_report -> dashboard -> enough_feedback? -> retrain_challenger -> (optional) promote

Promotion is MANUAL by default (python -m agricare.mlops.promote) so a human decides; set AGRICARE_AUTO_PROMOTE=1 to
let the DAG promote a challenger that beat the champion. Needs Airflow >= 2.4 and the project dependencies on the worker.

    export AGRICARE_HOME=/path/to/agricare-ai      # the project root (contains params.yaml)
    export AGRICARE_MODEL=resnet18
    # put this file in your Airflow dags folder (or set dags_folder to airflow/dags)
"""
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG

try:                                                   # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.providers.standard.operators.python import ShortCircuitOperator
except ImportError:                                    # Airflow 2.x
    from airflow.operators.bash import BashOperator
    from airflow.operators.python import ShortCircuitOperator

PROJECT = os.environ.get("AGRICARE_HOME", "/opt/agricare-ai")
MODEL = os.environ.get("AGRICARE_MODEL", "resnet18")
PY = os.environ.get("AGRICARE_PYTHON", "python")      # interpreter that has torch + the project dependencies
RUN = f"cd '{PROJECT}' && PYTHONPATH=src {PY} "
RETRY_DELAY_MIN = int(os.environ.get("AGRICARE_RETRY_DELAY_MIN", "5"))


def notify_failure(context) -> None:
    """Error handling: called by Airflow once a task has failed for good (after all retries).
    Writes one JSON line to logs/pipeline_failures.jsonl; plug an email / Slack call in here for real alerts."""
    ti = context["task_instance"]
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "dag": ti.dag_id, "task": ti.task_id,
             "run_id": context.get("run_id"), "try_number": ti.try_number, "error": str(context.get("exception"))[:500]}
    try:
        log = Path(PROJECT) / "logs" / "pipeline_failures.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass                                           # a broken alert must never hide the original failure
    print("PIPELINE FAILURE:", entry)


def enough_feedback() -> bool:
    """Gate: only retrain when enough labelled feedback photos have been collected.
    Runs in the project's own interpreter (torch is not installed in Airflow's environment)."""
    code = ("from agricare.config import load_params; from agricare.mlops.retrain import count_labeled_feedback; "
            "p = load_params(); print('RESULT', count_labeled_feedback(p), p['retrain']['min_feedback'])")
    out = subprocess.run([PY, "-c", code], cwd=PROJECT, env={**os.environ, "PYTHONPATH": "src"},
                         capture_output=True, text=True, check=True).stdout
    n, minimum = map(int, out.split("RESULT")[-1].split())
    print(f"labelled feedback photos: {n} / {minimum}")
    return n >= minimum


with DAG(
    dag_id="agricare_weekly_mlops",
    description="Drift monitoring, dashboard refresh and feedback-driven retraining",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,                                  # never two weekly loops at the same time
    default_args={
        "retries": 2,                                   # transient failure (file lock, MLflow busy): try again
        "retry_delay": timedelta(minutes=RETRY_DELAY_MIN),
        "retry_exponential_backoff": True,              # 5 min, then ~10 min
        "execution_timeout": timedelta(hours=3),        # a hung training run is killed and counted as a failure
        "on_failure_callback": notify_failure,
    },
    tags=["agricare", "mlops"],
) as dag:
    drift = BashOperator(task_id="drift_report", bash_command=RUN + "-m agricare.mlops.drift")
    dashboard = BashOperator(task_id="dashboard", bash_command=RUN + "-m agricare.mlops.dashboard")
    gate = ShortCircuitOperator(task_id="enough_feedback", python_callable=enough_feedback)
    retrain = BashOperator(task_id="retrain_challenger", bash_command=RUN + f"-m agricare.mlops.retrain --model {MODEL}")
    drift >> dashboard >> gate >> retrain

    if os.environ.get("AGRICARE_AUTO_PROMOTE") == "1":
        promote = BashOperator(task_id="promote_if_better",
                               bash_command=RUN + "-m agricare.mlops.promote || echo 'challenger not promoted'")
        retrain >> promote
