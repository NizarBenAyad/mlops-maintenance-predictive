import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import yaml

RENAME = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf", "HDF": "hdf", "PWF": "pwf", "OSF": "osf", "RNF": "rnf",
}

SCHEMA = pa.DataFrameSchema(
    columns={
        "udi": pa.Column(int, unique=True),
        "type": pa.Column(str, pa.Check.isin(["L", "M", "H"])),
        "air_temperature_k": pa.Column(float, pa.Check.in_range(290, 310)),
        "process_temperature_k": pa.Column(float, pa.Check.in_range(300, 320)),
        "rotational_speed_rpm": pa.Column(float, pa.Check.in_range(1000, 3000)),
        "torque_nm": pa.Column(float, pa.Check.in_range(0, 100)),
        "tool_wear_min": pa.Column(float, pa.Check.in_range(0, 300)),
        "machine_failure": pa.Column(int, pa.Check.isin([0, 1])),
    },
    checks=[
        pa.Check(lambda df: 0.01 <= df["machine_failure"].mean() <= 0.10,
                 error="taux de panne hors de l'intervalle attendu [1 %, 10 %]"),
    ],
    coerce=True,
)


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw(path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig").rename(columns=RENAME)


def validate(df: pd.DataFrame):
    try:
        SCHEMA.validate(df, lazy=True)
        return True, []
    except pa.errors.SchemaErrors as err:
        cases = err.failure_cases[["column", "check", "failure_case"]].astype(str)
        return False, cases.head(50).to_dict("records")


def main():
    params = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(params["data"]["raw_path"])

    df = load_raw(path)
    ok, errors = validate(df)

    report = {
        "date": datetime.now(timezone.utc).isoformat(),
        "fichier": str(path).replace("\\", "/"),
        "sha256": sha256(path),
        "n_lignes": int(len(df)),
        "decision": "ACCEPTE" if ok else "REJETE",
        "n_erreurs": len(errors),
        "erreurs": errors,
    }
    Path("reports").mkdir(exist_ok=True)
    out = Path("reports") / f"data_validation_{path.stem}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Decision : {report['decision']} ({len(errors)} erreur(s)) -> {out}")
    for e in errors[:10]:
        print(f"  - colonne={e['column']} | regle={e['check']} | valeur={e['failure_case']}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()