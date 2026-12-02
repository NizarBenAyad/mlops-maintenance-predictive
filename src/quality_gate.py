import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import yaml
from mlflow import MlflowClient

from src.train import TRACKING_URI

MODEL_NAME = "maintenance-predictive-model"


def production_metrics(client):
    try:
        v = client.get_model_version_by_alias(MODEL_NAME, "production")
    except Exception:
        return None, None
    return v.version, client.get_run(v.run_id).data.metrics


def check(regle, valeur, seuil, ok):
    return {"regle": regle, "valeur": valeur, "seuil": seuil, "ok": bool(ok)}


def main():
    gate = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))["gate"]
    result = json.loads(Path("reports/metrics.json").read_text(encoding="utf-8"))
    m = result["metrics"]

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    checks = [
        check("recall >= seuil", m["recall"], gate["min_recall"], m["recall"] >= gate["min_recall"]),
        check("precision >= seuil", m["precision"], gate["min_precision"], m["precision"] >= gate["min_precision"]),
        check("roc_auc >= seuil", m["roc_auc"], gate["min_roc_auc"], m["roc_auc"] >= gate["min_roc_auc"]),
    ]
    prod_version, prod = production_metrics(client)
    if prod:
        seuil = round(prod["recall"] - gate["tolerance"], 4)
        checks.append(check(f"recall >= production v{prod_version} - tolerance",
                            m["recall"], seuil, m["recall"] >= seuil))

    accepted = all(c["ok"] for c in checks)
    decision = "ACCEPTE" if accepted else "REJETE"

    report = {
        "date": datetime.now(timezone.utc).isoformat(),
        "run_id": result["run_id"],
        "config": result["config"],
        "decision": decision,
        "controles": checks,
        "version_production_comparee": prod_version,
    }

    client.set_tag(result["run_id"], "quality_gate", decision)
    if accepted:
        mv = mlflow.register_model(result["model_uri"], MODEL_NAME)
        client.set_model_version_tag(MODEL_NAME, mv.version, "quality_gate", decision)
        client.set_model_version_tag(MODEL_NAME, mv.version, "run_id", result["run_id"])
        client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)
        report["version_enregistree"] = mv.version

    out = Path("reports") / f"quality_gate_{Path(result['config']).stem}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"QUALITY GATE : {decision} -> {out}")
    for c in checks:
        print(f"  [{'OK' if c['ok'] else 'ECHEC'}] {c['regle']} : {c['valeur']} (seuil {c['seuil']})")
    if accepted:
        print(f"  Modele enregistre : {MODEL_NAME} v{report['version_enregistree']} (alias challenger)")
    sys.exit(0 if accepted else 1)


if __name__ == "__main__":
    main()
