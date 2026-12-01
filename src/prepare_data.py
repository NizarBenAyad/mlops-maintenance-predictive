import json
import sys
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split

from src.validate_data import load_raw, sha256, validate


def main():
    p = yaml.safe_load(open("configs/params.yaml", encoding="utf-8"))["data"]
    target = p["target"]

    df = load_raw(p["raw_path"])
    ok, errors = validate(df)
    if not ok:
        print(f"Donnees brutes REJETEES ({len(errors)} erreurs) : preparation arretee.")
        sys.exit(1)

    df = df.drop(columns=p["drop_columns"])

    train, test = train_test_split(
        df, test_size=p["test_size"], stratify=df[target], random_state=p["random_state"]
    )

    assert set(train.index).isdisjoint(test.index), "Fuite : lignes communes train/test"
    assert not set(p["drop_columns"]) & set(train.columns), "Fuite : colonne interdite"

    out = Path(p["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False, lineterminator="\n")
    test.to_csv(out / "test.csv", index=False, lineterminator="\n")

    manifest = {
        "source": p["raw_path"],
        "sha256_brut": sha256(p["raw_path"]),
        "sha256_train": sha256(out / "train.csv"),
        "sha256_test": sha256(out / "test.csv"),
        "n_train": len(train),
        "n_test": len(test),
        "taux_panne_train": round(float(train[target].mean()), 4),
        "taux_panne_test": round(float(test[target].mean()), 4),
        "colonnes_retirees": p["drop_columns"],
        "parametres": {k: p[k] for k in ("test_size", "random_state")},
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/data_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()