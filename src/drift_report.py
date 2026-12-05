import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.drift import DRIFT_WINDOW, PSI_THRESHOLD, compute_drift


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)
    parser.add_argument("--log", default="data/predictions/predictions.jsonl")
    parser.add_argument("--dernieres", type=int, default=DRIFT_WINDOW)
    args = parser.parse_args()

    reference = pd.read_csv("models/production/reference.csv")
    lines = Path(args.log).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()][-args.dernieres:]
    current = pd.DataFrame([r["entrees"] for r in records])
    taux_intervention = sum(r["panne_predite"] for r in records) / len(records)

    drift = compute_drift(reference, current)
    variables = [f for f, d in drift.items() if d["derive"]]

    if variables:
        decision = "DERIVE_DETECTEE"
        action = ("Analyser la cause avec le responsable maintenance, collecter les vrais "
                  "resultats (feedback), puis reentrainer et repasser la quality gate")
    else:
        decision = "STABLE"
        action = "Aucune action"

    report = {
        "date": datetime.now(timezone.utc).isoformat(),
        "scenario": args.nom,
        "n_predictions": len(records),
        "seuil_psi": PSI_THRESHOLD,
        "taux_intervention": round(taux_intervention, 4),
        "variables_en_derive": variables,
        "decision": decision,
        "action": action,
        "detail": drift,
    }
    out = Path("reports") / f"drift_{args.nom}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"DERIVE : {decision} -> {out}")
    for f, d in drift.items():
        print(f"  [{'DERIVE' if d['derive'] else 'OK'}] {f} : PSI = {d['psi']}")
    print(f"  Taux d'intervention : {taux_intervention:.1%}")
    print(f"  Action : {action}")
    sys.exit(1 if variables else 0)


if __name__ == "__main__":
    main()
