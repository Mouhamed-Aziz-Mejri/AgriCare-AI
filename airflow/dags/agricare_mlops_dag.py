"""Weekly MLOps loop for AgriCare AI.

    drift_report -> dashboard -> enough_feedback? -> retrain_challenger -> (optional) promote

Promotion is MANUAL by default (python -m agricare.mlops.promote) so a human decides; set AGRICARE_AUTO_PROMOTE=1 to
let the DAG promote a challenger that beat the champion. Needs Airflow >= 2.4 and the project dependencies on the worker.

    export AGRICARE_HOME=/path/to/agricare-ai      # the project root (contains params.yaml)
    export AGRICARE_MODEL=resnet18
    # put this file in your Airflow dags folder (or set dags_folder to airflow/dags)
"""
import os
from datetime import datetime, timedelta

from airflow import DAG

try:                                                   # Airflow 3
    from airflow.providers.standard.operators.bash import BashOperator
    from airflow.providers.standard.operators.python import ShortCircuitOperator
except ImportError:                                    # Airflow 2.x
    from airflow.operators.bash import BashOperator
    from airflow.operators.python import ShortCircuitOperator

PROJECT = os.environ.get("AGRICARE_HOME", "/opt/agricare-ai")
MODEL = os.environ.get("AGRICARE_MODEL", "resnet18")
RUN = f"cd '{PROJECT}' && PYTHONPATH=src "


def enough_feedback() -> bool:
    """Gate: only retrain when enough labelled feedback photos have been collected."""
    import sys
    sys.path.insert(0, f"{PROJECT}/src")
    os.chdir(PROJECT)
    from agricare.config import load_params
    from agricare.mlops.retrain import count_labeled_feedback

    params = load_params()
    n = count_labeled_feedback(params)
    print(f"labelled feedback photos: {n} / {params['retrain']['min_feedback']}")
    return n >= params["retrain"]["min_feedback"]


with DAG(
    dag_id="agricare_weekly_mlops",
    description="Drift monitoring, dashboard refresh and feedback-driven retraining",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["agricare", "mlops"],
) as dag:
    drift = BashOperator(task_id="drift_report", bash_command=RUN + "python -m agricare.mlops.drift")
    dashboard = BashOperator(task_id="dashboard", bash_command=RUN + "python -m agricare.mlops.dashboard")
    gate = ShortCircuitOperator(task_id="enough_feedback", python_callable=enough_feedback)
    retrain = BashOperator(task_id="retrain_challenger", bash_command=RUN + f"python -m agricare.mlops.retrain --model {MODEL}")
    drift >> dashboard >> gate >> retrain

    if os.environ.get("AGRICARE_AUTO_PROMOTE") == "1":
        promote = BashOperator(task_id="promote_if_better",
                               bash_command=RUN + "python -m agricare.mlops.promote || echo 'challenger not promoted'")
        retrain >> promote
