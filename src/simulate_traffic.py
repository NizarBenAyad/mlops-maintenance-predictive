import argparse
import random
import time
from collections import Counter

import httpx
import pandas as pd


def transform(row, scenario, rng):
    if scenario == "canicule":
        row["air_temperature_k"] = round(row["air_temperature_k"] + 5, 1)
        row["process_temperature_k"] = round(row["process_temperature_k"] + 5, 1)
    elif scenario == "capteur" and rng.random() < 0.3:
        row["torque_nm"] = -1.0
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["stable", "canicule", "capteur"], default="stable")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--pause", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feedback", action="store_true")
    args = parser.parse_args()

    sample = pd.read_csv("data/processed/test.csv").sample(n=args.n, replace=True, random_state=args.seed)
    labels = sample["machine_failure"].tolist()
    rows = sample.drop(columns=["machine_failure"]).to_dict("records")
    rng = random.Random(args.seed)

    codes, decisions, retours = Counter(), Counter(), Counter()
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for row, label in zip(rows, labels):
            r = client.post("/predict", json=transform(row, args.scenario, rng))
            codes[r.status_code] += 1
            if r.status_code == 200:
                body = r.json()
                decisions[body["decision"]] += 1
                if args.feedback:
                    f = client.post("/feedback", json={
                        "prediction_id": body["prediction_id"],
                        "panne_reelle": bool(label),
                    })
                    retours[f.status_code] += 1
            time.sleep(args.pause)

    print(f"Scenario : {args.scenario} ({args.n} requetes)")
    print(f"Codes HTTP : {dict(codes)}")
    print(f"Decisions : {dict(decisions)}")
    if args.feedback:
        print(f"Feedback envoyes : {dict(retours)}")


if __name__ == "__main__":
    main()
