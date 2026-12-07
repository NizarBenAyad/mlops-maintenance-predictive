import json
import os
import shutil
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.features import NUMERIC
from src.quality_gate import MODEL_NAME
from src.train import TRACKING_URI

OUT = Path("models/production")


def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    v = client.get_model_version_by_alias(MODEL_NAME, "production")
    run = client.get_run(v.run_id)

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    local = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MODEL_NAME}/{v.version}", dst_path=str(OUT / "model")
    )

    train = pd.read_csv("data/processed/train.csv")
    train[NUMERIC].to_csv(OUT / "reference.csv", index=False, lineterminator="\n")

    info = {
        "model_name": MODEL_NAME,
        "model_version": str(v.version),
        "run_id": v.run_id,
        "threshold": float(run.data.params["model.threshold"]),
        "metrics": run.data.metrics,
        "model_path": os.path.relpath(local, Path.cwd()),
    }
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
