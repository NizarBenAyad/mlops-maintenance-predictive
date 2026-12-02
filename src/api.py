import json
import os
import uuid
from pathlib import Path
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/production"))


class MachineInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [{
                "type": "M",
                "air_temperature_k": 298.1,
                "process_temperature_k": 308.6,
                "rotational_speed_rpm": 1551,
                "torque_nm": 42.8,
                "tool_wear_min": 0,
            }]
        },
    )

    type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(ge=290, le=310)
    process_temperature_k: float = Field(ge=300, le=320)
    rotational_speed_rpm: float = Field(ge=1000, le=3000)
    torque_nm: float = Field(ge=0, le=100)
    tool_wear_min: float = Field(ge=0, le=300)


class PredictionOutput(BaseModel):
    prediction_id: str
    probabilite_panne: float
    panne_predite: bool
    decision: str
    seuil: float
    model_version: str


def load_model():
    info = json.loads((MODEL_DIR / "model_info.json").read_text(encoding="utf-8"))
    model = mlflow.sklearn.load_model(info["model_path"])
    return model, info


MODEL, INFO = load_model()

app = FastAPI(
    title="API Maintenance predictive",
    description="Predit le risque de panne d'une machine a partir de ses mesures capteurs.",
    version="1.0.0",
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_name": INFO["model_name"],
        "model_version": INFO["model_version"],
        "run_id": INFO["run_id"],
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(machine: MachineInput):
    X = pd.DataFrame([machine.model_dump()])
    proba = float(MODEL.predict_proba(X)[0, 1])
    panne = proba >= INFO["threshold"]
    return PredictionOutput(
        prediction_id=str(uuid.uuid4()),
        probabilite_panne=round(proba, 4),
        panne_predite=panne,
        decision="PLANIFIER_INTERVENTION" if panne else "AUCUNE_ACTION",
        seuil=INFO["threshold"],
        model_version=INFO["model_version"],
    )