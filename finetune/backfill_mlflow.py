"""One-time backfill: log eval results that already exist on disk into MLflow,
so the dashboard has real historical comparison data from day one without
re-running any training or eval (those old runs predate this tracking setup
and never wrote a training_log.json, so only their final eval numbers exist).

Run once from the repo root:
    python finetune/backfill_mlflow.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mlflow_tracking import init_tracking  # noqa: E402

EVAL_DIR = ROOT / "eval"

# (results file, dataset_size, base_model, adapter_dir or None, run_name)
ENTRIES = [
    ("local_qwen3_4b_results.json", 0, "Qwen/Qwen3-4B-Instruct-2507", None, "medqa-0-base-backfilled"),
    (
        "local_qwen3_4b_ft_100_results.json",
        100,
        "Qwen/Qwen3-4B-Instruct-2507",
        "finetune/adapters/qwen3-4b-medqa-100",
        "medqa-100-backfilled",
    ),
    (
        "local_qwen3_4b_ft_1000_results.json",
        1000,
        "Qwen/Qwen3-4B-Instruct-2507",
        "finetune/adapters/qwen3-4b-medqa-1000",
        "medqa-1000-backfilled",
    ),
    (
        "local_qwen3_4b_ft_5000_results.json",
        5000,
        "Qwen/Qwen3-4B-Instruct-2507",
        "finetune/adapters/qwen3-4b-medqa-5000",
        "medqa-5000-backfilled",
    ),
    ("local_phi4_mini_results.json", 0, "microsoft/Phi-4-mini-instruct", None, "phi4-mini-base-backfilled"),
]


def log_eval_run(fname: str, dataset_size: int, base_model: str, adapter_dir: str | None, run_name: str) -> None:
    path = EVAL_DIR / fname
    if not path.exists():
        print(f"skip (missing): {fname}")
        return
    cells = json.loads(path.read_text(encoding="utf-8"))
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({"dataset_size": dataset_size, "base_model": base_model, "adapter_dir": adapter_dir or ""})
        mlflow.set_tags({"dataset_size": str(dataset_size), "kind": "eval-only", "backfilled": "true"})
        metrics = {}
        for cell in cells:
            metrics[f"eval_{cell['strategy']}_spec_adherence"] = cell["spec_adherence"]
            metrics[f"eval_{cell['strategy']}_robustness"] = cell["robustness"]
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(path), artifact_path="eval_results")
    print(f"logged: {run_name}  ({fname})")


def log_crashed_run() -> None:
    """finetune/adapters/qwen3-4b-medqa-10178 exists but is empty. run_ablation_v2.sh's
    own comment ("crashed run, now fixed") documents this as a real historical failure
    that predates this tracking setup, so it's backfilled as FAILED rather than invented."""
    mlflow.start_run(run_name="medqa-10178-e0.75-crashed-backfilled")
    mlflow.log_params({"dataset_size": 10178, "epochs": 0.75, "base_model": "Qwen/Qwen3-4B-Instruct-2507"})
    mlflow.set_tags({"dataset_size": "10178", "kind": "training", "backfilled": "true"})
    mlflow.log_text(
        "Backfilled from project history: finetune/run_ablation_v2.sh documents this run "
        "(train-size=10178, epochs=0.75) as crashed before MLflow tracking existed. No "
        "traceback was captured at the time -- this run only exists to keep the failed-run "
        "log honest about what actually happened, not to fabricate detail that wasn't recorded.",
        "crash_note.txt",
    )
    mlflow.set_tag("failure_stage", "training")
    mlflow.end_run(status="FAILED")
    print("logged: medqa-10178-e0.75-crashed-backfilled (FAILED)")


def main() -> None:
    init_tracking()
    for entry in ENTRIES:
        log_eval_run(*entry)
    log_crashed_run()


if __name__ == "__main__":
    main()
