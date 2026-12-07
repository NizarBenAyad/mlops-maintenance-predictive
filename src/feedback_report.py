import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def ratio(a, b):
    return round(a / b, 4) if b else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nom", required=True)
    parser.add_argument("--predictions", default="data/predictions/predictions.jsonl")
    parser.add_argument("--feedback", default="data/predictions/feedback.jsonl")
    args = parser.parse_args()

    params = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))
    costs, gate = params["costs"], params["gate"]
    info = json.loads(Path("models/production/model_info.json").read_text(encoding="utf-8"))
    version = info["model_version"]

    predictions = {p["prediction_id"]: p for p in read_jsonl(args.predictions) if p["model_version"] == version}
    pairs = [
        (predictions[f["prediction_id"]]["panne_predite"], f["panne_reelle"])
        for f in read_jsonl(args.feedback)
        if f["prediction_id"] in predictions
    ]
    if not pairs:
        print(f"Aucun feedback pour le modele v{version}")
        sys.exit(1)

    tp = sum(p and r for p, r in pairs)
    fp = sum(p and not r for p, r in pairs)
    fn = sum(not p and r for p, r in pairs)
    tn = sum(not p and not r for p, r in pairs)
    recall, precision = ratio(tp, tp + fn), ratio(tp, tp + fp)
    cout = fn * costs["false_negative"] + fp * costs["false_positive"]
    hors_ligne = info["metrics"]
    n_test = int(hors_ligne["tp"] + hors_ligne["fp"] + hors_ligne["fn"] + hors_ligne["tn"])

    problemes = []
    if recall is not None and recall < gate["min_recall"]:
        problemes.append(f"recall reel {recall} < {gate['min_recall']}")
    if precision is not None and precision < gate["min_precision"]:
        problemes.append(f"precision reelle {precision} < {gate['min_precision']}")

    if problemes:
        decision = "PERFORMANCE_DEGRADEE"
        action = ("Reentrainer avec les donnees recentes etiquetees par le feedback et repasser la quality gate ; "
                  "rollback vers previous_production si l'impact metier est critique")
    else:
        decision = "CONFORME"
        action = "Aucune action : la performance reelle confirme l'evaluation hors ligne"

    report = {
        "date": datetime.now(timezone.utc).isoformat(),
        "nom": args.nom,
        "model_version": version,
        "n_feedback": len(pairs),
        "matrice": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "reel": {
            "recall": recall,
            "precision": precision,
            "taux_intervention": ratio(tp + fp, len(pairs)),
            "cout_metier_eur": cout,
            "cout_pour_1000_machines_eur": round(cout / len(pairs) * 1000),
        },
        "hors_ligne": {
            "recall": hors_ligne["recall"],
            "precision": hors_ligne["precision"],
            "cout_pour_1000_machines_eur": round(hors_ligne["cout_metier_eur"] / n_test * 1000),
        },
        "problemes": problemes,
        "decision": decision,
        "action": action,
    }
    out = Path("reports") / f"feedback_{args.nom}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"FEEDBACK modele v{version} : {decision} -> {out}")
    print(f"  {len(pairs)} retours terrain | TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"  Recall     reel {recall}  | hors ligne {hors_ligne['recall']}")
    print(f"  Precision  reelle {precision} | hors ligne {hors_ligne['precision']}")
    print(f"  Cout pour 1000 machines : reel {report['reel']['cout_pour_1000_machines_eur']} EUR"
          f" | hors ligne {report['hors_ligne']['cout_pour_1000_machines_eur']} EUR")
    print(f"  Action : {action}")
    sys.exit(1 if problemes else 0)


if __name__ == "__main__":
    main()
