import argparse
import json
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, ENGINEERED, NUMERIC, add_features

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "maintenance-predictive"
SKOPS_TRUSTED_TYPES = ["src.features.add_features", "sklearn.tree._tree.Tree"]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "inconnu"


def load_xy(path, target):
    df = pd.read_csv(path)
    X = df.drop(columns=[target]).astype({c: float for c in NUMERIC})
    return X, df[target]


def build_pipeline(m: dict, seed: int) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC + ENGINEERED),
    ])
    if m["type"] == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=m["n_estimators"],
            max_depth=m["max_depth"],
            min_samples_leaf=m["min_samples_leaf"],
            class_weight=m["class_weight"],
            random_state=seed,
            n_jobs=-1,
        )
    elif m["type"] == "logistic_regression":
        clf = LogisticRegression(C=m["C"], class_weight=m["class_weight"], max_iter=1000)
    else:
        raise ValueError(f"Modele inconnu : {m['type']}")
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("pre", pre),
        ("clf", clf),
    ])


def choose_threshold(m, seed, X, y, costs, min_precision) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = cross_val_predict(build_pipeline(m, seed), X, y, cv=cv, method="predict_proba")[:, 1]
    y = np.asarray(y)
    best = {"threshold": 0.5, "cout": None, "precision": None, "recall": None}
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = proba >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        if precision < min_precision:
            continue
        cout = fn * costs["false_negative"] + fp * costs["false_positive"]
        if best["cout"] is None or cout < best["cout"]:
            best = {
                "threshold": float(t),
                "cout": cout,
                "precision": round(precision, 4),
                "recall": round(tp / (tp + fn), 4),
            }
    return best


def evaluate(model, X, y, threshold, costs) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "recall": round(float(recall_score(y, pred)), 4),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, proba)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "cout_metier_eur": int(fn * costs["false_negative"] + fp * costs["false_positive"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/params.yaml")
    args = parser.parse_args()

    params = yaml.safe_load(open(args.config, encoding="utf-8"))
    d, m = params["data"], params["model"]
    X_train, y_train = load_xy(Path(d["processed_dir"]) / "train.csv", d["target"])
    X_test, y_test = load_xy(Path(d["processed_dir"]) / "test.csv", d["target"])
    manifest = json.loads(Path("reports/data_manifest.json").read_text(encoding="utf-8"))

    choix = None
    if m["threshold"] == "auto":
        choix = choose_threshold(
            m, d["random_state"], X_train, y_train, params["costs"],
            params["gate"]["min_precision"] + 0.05,
        )
        threshold = choix["threshold"]
    else:
        threshold = float(m["threshold"])

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    with mlflow.start_run(run_name=m["type"]) as run:
        pipe = build_pipeline(m, d["random_state"])
        pipe.fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test, threshold, params["costs"])

        logged = {**m, "threshold": threshold, "threshold_mode": "auto" if choix else "fixe"}
        mlflow.log_params({f"model.{k}": v for k, v in logged.items()})
        mlflow.log_params({
            "data.test_size": d["test_size"],
            "data.random_state": d["random_state"],
            "config": args.config,
        })
        mlflow.set_tags({
            "git_commit": git_commit(),
            "sha256_brut": manifest["sha256_brut"],
            "sha256_train": manifest["sha256_train"],
            "sha256_test": manifest["sha256_test"],
        })
        mlflow.log_metrics(metrics)
        if choix and choix["cout"] is not None:
            mlflow.log_metrics({
                "cv_cout_metier_eur": choix["cout"],
                "cv_precision": choix["precision"],
                "cv_recall": choix["recall"],
            })
        mlflow.log_artifact("reports/data_manifest.json")
        mlflow.log_artifact(args.config)

        signature = infer_signature(X_train, pipe.predict_proba(X_train)[:, 1])
        info = mlflow.sklearn.log_model(
            pipe,
            name="model",
            signature=signature,
            input_example=X_train.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        result = {
            "run_id": run.info.run_id,
            "model_uri": info.model_uri,
            "config": args.config,
            "model": logged,
            "choix_du_seuil": choix,
            "metrics": metrics,
        }

    Path("reports/metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
