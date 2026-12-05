import pandas as pd

from src.drift import compute_drift

REFERENCE = pd.read_csv("data/processed/train.csv")
SAMPLE = pd.read_csv("data/processed/test.csv").sample(200, random_state=0)


def test_pas_de_derive_sur_donnees_similaires():
    result = compute_drift(REFERENCE, SAMPLE)
    assert not any(d["derive"] for d in result.values())


def test_derive_detectee_en_canicule():
    current = SAMPLE.copy()
    current["air_temperature_k"] += 5
    current["process_temperature_k"] += 5
    result = compute_drift(REFERENCE, current)
    assert result["air_temperature_k"]["derive"]
    assert result["process_temperature_k"]["derive"]
