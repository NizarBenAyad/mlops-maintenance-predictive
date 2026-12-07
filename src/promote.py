import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src.quality_gate import MODEL_NAME
from src.train import TRACKING_URI

JOURNAL = Path("reports/decisions.jsonl")


def get_alias(client, alias):
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except Exception:
        return None


def metrics_of(client, version):
    return client.get_run(version.run_id).data.metrics


def log_decision(action, decision, details):
    entry = {
        "date": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "decision": decision,
        **details,
    }
    JOURNAL.parent.mkdir(exist_ok=True)
    with JOURNAL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, indent=2, ensure_ascii=False))


def promote(client, motif):
    challenger = get_alias(client, "challenger")
    if challenger is None:
        log_decision("promotion", "REFUSEE", {"raison": "aucun modele challenger", "motif": motif})
        return 1

    production = get_alias(client, "production")
    c = metrics_of(client, challenger)
    details = {
        "challenger": challenger.version,
        "cout_challenger": c["cout_metier_eur"],
        "motif": motif,
    }

    if production is not None:
        p = metrics_of(client, production)
        details |= {"production": production.version, "cout_production": p["cout_metier_eur"]}
        if c["cout_metier_eur"] >= p["cout_metier_eur"]:
            details["raison"] = "aucune amelioration du cout metier par rapport a la production"
            client.set_model_version_tag(MODEL_NAME, challenger.version, "promotion", "REFUSEE")
            client.delete_registered_model_alias(MODEL_NAME, "challenger")
            log_decision("promotion", "REFUSEE", details)
            return 1
        client.set_registered_model_alias(MODEL_NAME, "previous_production", production.version)

    client.set_registered_model_alias(MODEL_NAME, "production", challenger.version)
    client.delete_registered_model_alias(MODEL_NAME, "challenger")
    client.set_model_version_tag(MODEL_NAME, challenger.version, "promotion", "ACCEPTEE")
    log_decision("promotion", "ACCEPTEE", details)
    return 0


def rollback(client, motif):
    previous = get_alias(client, "previous_production")
    production = get_alias(client, "production")
    if previous is None or production is None:
        log_decision("rollback", "IMPOSSIBLE", {"raison": "aucune version precedente", "motif": motif})
        return 1

    client.set_registered_model_alias(MODEL_NAME, "production", previous.version)
    client.delete_registered_model_alias(MODEL_NAME, "previous_production")
    client.set_model_version_tag(MODEL_NAME, production.version, "rollback", motif)
    log_decision("rollback", "EFFECTUE", {
        "de_version": production.version,
        "vers_version": previous.version,
        "motif": motif,
    })
    return 0


def status(client):
    for alias in ("production", "previous_production", "challenger"):
        v = get_alias(client, alias)
        print(f"{alias:20} -> {f'v{v.version}' if v else '-'}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["promote", "rollback", "status"])
    parser.add_argument("--motif", default="")
    args = parser.parse_args()

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    if args.action == "promote":
        code = promote(client, args.motif)
    elif args.action == "rollback":
        code = rollback(client, args.motif)
    else:
        code = status(client)
    sys.exit(code)


if __name__ == "__main__":
    main()
