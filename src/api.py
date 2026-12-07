import json
import os
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src.drift import DRIFT_WINDOW, MIN_DRIFT_SAMPLES, compute_drift
from src.features import NUMERIC

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models/production"))
PREDICTIONS_LOG = Path(os.getenv("PREDICTIONS_LOG", "data/predictions/predictions.jsonl"))
FEEDBACK_LOG = Path(os.getenv("FEEDBACK_LOG", "data/predictions/feedback.jsonl"))
DRIFT_EVERY = 20

PREDICTIONS = Counter("predictions_total", "Nombre de predictions servies", ["decision"])
VALIDATION_ERRORS = Counter("validation_errors_total", "Requetes rejetees par le contrat d'entree")
LATENCY = Histogram("prediction_latency_seconds", "Duree de calcul d'une prediction")
PROBABILITY = Histogram(
    "prediction_probability",
    "Probabilite de panne predite",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
FEATURE_MEAN = Gauge("input_feature_mean", "Moyenne glissante des variables d'entree", ["feature"])
DRIFT_PSI = Gauge("drift_psi", "Indice PSI de derive par variable", ["feature"])
MODEL_INFO = Gauge("model_info", "Modele actuellement servi", ["version", "run_id"])
FEEDBACKS = Counter("feedback_total", "Retours terrain recus", ["panne_reelle"])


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


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: str
    panne_reelle: bool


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
    reference = pd.read_csv(MODEL_DIR / "reference.csv")
    return model, info, reference


MODEL, INFO, REFERENCE = load_model()
MODEL_INFO.labels(version=INFO["model_version"], run_id=INFO["run_id"]).set(1)
WINDOW = deque(maxlen=DRIFT_WINDOW)
STATE = {"n": 0}

app = FastAPI(
    title="API Maintenance predictive",
    description="Predit le risque de panne d'une machine a partir de ses mesures capteurs.",
    version="1.2.0",
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    VALIDATION_ERRORS.inc()
    return await request_validation_exception_handler(request, exc)


def update_monitoring(entrees: dict):
    WINDOW.append({f: entrees[f] for f in NUMERIC})
    STATE["n"] += 1
    window = pd.DataFrame(WINDOW)
    for f in NUMERIC:
        FEATURE_MEAN.labels(feature=f).set(float(window[f].mean()))
    if len(WINDOW) >= MIN_DRIFT_SAMPLES and STATE["n"] % DRIFT_EVERY == 0:
        for f, d in compute_drift(REFERENCE, window).items():
            DRIFT_PSI.labels(feature=f).set(d["psi"])


def append_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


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
    start = time.perf_counter()
    entrees = machine.model_dump()
    proba = float(MODEL.predict_proba(pd.DataFrame([entrees]))[0, 1])
    panne = proba >= INFO["threshold"]
    decision = "PLANIFIER_INTERVENTION" if panne else "AUCUNE_ACTION"
    LATENCY.observe(time.perf_counter() - start)

    PREDICTIONS.labels(decision=decision).inc()
    PROBABILITY.observe(proba)
    update_monitoring(entrees)

    output = PredictionOutput(
        prediction_id=str(uuid.uuid4()),
        probabilite_panne=round(proba, 4),
        panne_predite=panne,
        decision=decision,
        seuil=INFO["threshold"],
        model_version=INFO["model_version"],
    )
    append_jsonl(PREDICTIONS_LOG, {
        "prediction_id": output.prediction_id,
        "date": datetime.now(timezone.utc).isoformat(),
        "model_version": output.model_version,
        "entrees": entrees,
        "probabilite_panne": output.probabilite_panne,
        "panne_predite": panne,
    })
    return output


@app.post("/feedback", status_code=201)
def feedback(retour: FeedbackInput):
    record = {
        "prediction_id": retour.prediction_id,
        "panne_reelle": retour.panne_reelle,
        "date": datetime.now(timezone.utc).isoformat(),
    }
    append_jsonl(FEEDBACK_LOG, record)
    FEEDBACKS.labels(panne_reelle=str(retour.panne_reelle).lower()).inc()
    return {"statut": "enregistre", **record}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
