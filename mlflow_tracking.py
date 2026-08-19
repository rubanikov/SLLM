"""Shared MLflow setup for this project: one local, file-backed tracking server.

Every training/eval run in finetune/ and eval/ logs into the same SQLite
metadata store and local artifact store, so all ablation runs (across dataset
sizes, epochs, and eval strategies) show up side by side in one dashboard.

View it with:
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
run from the repo root, then open http://127.0.0.1:5000
"""

from __future__ import annotations

from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parent
TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
EXPERIMENT_NAME = "qwen3-4b-medqa-qlora"


def init_tracking() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def find_run_id(adapter_path: str | Path | None) -> str | None:
    """Look up the MLflow run that produced a given adapter, if any.

    train_qlora.py drops a mlflow_run_id.txt next to the saved adapter so eval
    scripts can log results back into the same run instead of a disconnected one.
    """
    if not adapter_path:
        return None
    marker = Path(adapter_path) / "mlflow_run_id.txt"
    if marker.exists():
        return marker.read_text(encoding="utf-8").strip()
    return None
