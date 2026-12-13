"""Promote the challenger: back up best.pt, install challenger.pt as best.pt, set MLflow alias 'production'.
Restart the API afterwards (uvicorn --reload picks the new file up automatically).

    python -m agricare.mlops.promote            # only if reports/retrain_result.json says promote=true
    python -m agricare.mlops.promote --force
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from agricare.config import load_params


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    params = load_params()
    res_path = Path(params["train"]["reports_dir"]) / "retrain_result.json"
    if not res_path.exists():
        sys.exit("No retrain result. Run: python -m agricare.mlops.retrain")
    res = json.loads(res_path.read_text())
    if res.get("status") == "skipped" or not res.get("challenger_path"):
        sys.exit("Nothing to promote (retraining was skipped).")
    if not res["promote"] and not args.force:
        sys.exit("The challenger did not beat the champion (see reports/retrain_result.json). Use --force to override.")

    ckpt_dir = Path(params["train"]["checkpoint_dir"]) / res["model"]
    best, challenger = ckpt_dir / "best.pt", Path(res["challenger_path"])
    backup = ckpt_dir / f"best_prev_{time.strftime('%Y%m%d_%H%M%S')}.pt"
    shutil.copy2(best, backup)
    shutil.copy2(challenger, best)
    print(f"champion backed up -> {backup.name}; challenger installed -> {best}")

    if res.get("registered_version") and params["mlflow"]["enabled"]:
        try:
            from mlflow.tracking import MlflowClient
            from agricare.mlops import tracking
            tracking.setup(params)
            MlflowClient().set_registered_model_alias(params["retrain"]["registered_model"], "production", str(res["registered_version"]))
            print(f"MLflow: {params['retrain']['registered_model']} v{res['registered_version']} -> alias 'production'")
        except Exception as e:  # noqa: BLE001
            print(f"MLflow alias skipped: {e}")


if __name__ == "__main__":
    main()
