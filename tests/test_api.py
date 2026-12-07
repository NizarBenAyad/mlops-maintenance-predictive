from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)

VALID = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_machine_saine():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probabilite_panne"] <= 1
    assert body["panne_predite"] is False
    assert body["decision"] == "AUCUNE_ACTION"


def test_predict_surcharge_detectee():
    r = client.post("/predict", json={**VALID, "type": "L", "torque_nm": 70, "tool_wear_min": 240})
    assert r.status_code == 200
    assert r.json()["panne_predite"] is True


def test_type_inconnu_rejete():
    r = client.post("/predict", json={**VALID, "type": "X"})
    assert r.status_code == 422


def test_valeur_hors_bornes_rejetee():
    r = client.post("/predict", json={**VALID, "torque_nm": -5})
    assert r.status_code == 422


def test_champ_manquant_rejete():
    data = dict(VALID)
    del data["air_temperature_k"]
    r = client.post("/predict", json=data)
    assert r.status_code == 422


def test_champ_inconnu_rejete():
    r = client.post("/predict", json={**VALID, "twf": 1})
    assert r.status_code == 422


def test_metriques_exposees():
    client.post("/predict", json=VALID)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "predictions_total" in r.text
    assert "validation_errors_total" in r.text
    assert "drift_psi" in r.text


def test_feedback_enregistre():
    prediction = client.post("/predict", json=VALID).json()
    r = client.post("/feedback", json={"prediction_id": prediction["prediction_id"], "panne_reelle": False})
    assert r.status_code == 201
    assert r.json()["statut"] == "enregistre"


def test_feedback_invalide_rejete():
    r = client.post("/feedback", json={"prediction_id": "abc", "panne_reelle": "peut-etre"})
    assert r.status_code == 422
