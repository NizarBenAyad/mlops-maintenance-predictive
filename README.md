# Maintenance prédictive — Mettre en production un modèle traçable

Projet MLOps de bout en bout : à partir des mesures capteurs d'une machine industrielle, prédire une panne
pour que le **responsable maintenance** planifie une intervention préventive avant l'arrêt de production.

La valeur du projet porte sur la **maîtrise du cycle de vie** (données, entraînement, validation, déploiement,
surveillance, feedback, rollback) et sur les **preuves versionnées** de chaque décision, pas sur la complexité
du modèle (une random forest).

![CI MLOps](https://github.com/NizarBenAyad/mlops-maintenance-predictive/actions/workflows/ci.yml/badge.svg)

---

## Le problème en bref

| | |
|---|---|
| **Décision** | Planifier ou non une intervention préventive sur une machine |
| **Utilisateur** | Responsable maintenance de l'atelier |
| **Cible** | `Machine failure` (1 = panne), classification binaire |
| **Données** | [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601) (UCI) — 10 000 machines, 3,4 % de pannes |
| **Coût des erreurs** | Panne ratée : 10 000 € — fausse alerte : 500 € (rapport 20 pour 1) |
| **Modèle en production** | Random forest, recall 0,87, précision 0,73, ROC-AUC 0,98, coût 101 000 € sur 2000 machines de test |

Détails : [`docs/cadrage.md`](docs/cadrage.md).

---

## Architecture

```mermaid
flowchart LR
    A[data/raw<br/>ai4i2020.csv] --> B[validate_data<br/>contrat pandera]
    B --> C[prepare_data<br/>train/test + SHA-256]
    C --> D[train<br/>MLflow]
    D --> E{quality_gate}
    E -- rejeté --> X[Arrêt]
    E -- accepté --> F[Registre MLflow<br/>@challenger]
    F --> G{promote<br/>coût < production ?}
    G -- non --> Y[Non-promotion]
    G -- oui --> H[@production]
    H --> I[export_model]
    I --> J[API FastAPI<br/>Docker]
    J --> K[Prometheus]
    K --> L[Grafana + alertes]
    J --> M[Journal des prédictions<br/>+ feedback]
    M --> N[drift_report<br/>feedback_report]
    N -. réentraînement / rollback .-> D
```

---

## Prérequis

- Linux ou Windows avec **WSL 2 (Ubuntu)**
- **Python 3.14** (versions figées dans `requirements-lock.txt`)
- **Docker Desktop** avec Docker Compose (intégration WSL activée)
- Git

## Installation

```bash
git clone https://github.com/NizarBenAyad/mlops-maintenance-predictive.git
cd mlops-maintenance-predictive
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

## Commande unique

```bash
./run_pipeline.sh
```

Le script enchaîne les 8 étapes et **s'arrête à la première erreur** (données invalides, modèle rejeté par la
quality gate, promotion refusée, test en échec) : dans ce cas, le modèle déjà en production reste en service.

| Étape | Commande | Résultat |
|---|---|---|
| 1. Validation des données | `python -m src.validate_data` | `reports/data_validation_ai4i2020.json` |
| 2. Préparation et découpage | `python -m src.prepare_data` | `data/processed/`, `reports/data_manifest.json` |
| 3. Entraînement | `python -m src.train` | run MLflow, `reports/metrics.json` |
| 4. Quality gate | `python -m src.quality_gate` | `reports/quality_gate_params.json`, alias `@challenger` |
| 5. Promotion | `python -m src.promote promote` | alias `@production`, `reports/decisions.jsonl` |
| 6. Export | `python -m src.export_model` | `models/production/` (modèle + données de référence) |
| 7. Tests | `python -m pytest` | 12 tests |
| 8. Déploiement | `docker compose up --build -d` | API, Prometheus, Grafana |

## Services

| Service | Adresse | Identifiants |
|---|---|---|
| API (documentation interactive) | http://localhost:8000/docs | — |
| Prometheus (cibles, alertes) | http://localhost:9090 | — |
| Grafana (tableau de bord *MLOps → Maintenance predictive*) | http://localhost:3000 | `admin` / `admin` |
| MLflow (expériences, registre) | `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` puis http://localhost:5000 | — |

### Contrat d'API

| Route | Rôle |
|---|---|
| `GET /health` | État du service et version du modèle servi |
| `POST /predict` | Probabilité de panne et décision (`PLANIFIER_INTERVENTION` / `AUCUNE_ACTION`) |
| `POST /feedback` | Retour terrain : la machine est-elle réellement tombée en panne ? |
| `GET /metrics` | Métriques Prometheus (prédictions, rejets, latence, dérive) |

Toute requête hors contrat (type inconnu, valeur hors bornes physiques, champ manquant ou inconnu) est
rejetée avec un code **422** et le détail des erreurs.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"type":"L","air_temperature_k":298.1,"process_temperature_k":308.6,"rotational_speed_rpm":1551,"torque_nm":70,"tool_wear_min":240}'
```

---

## Démonstrations

### Cas d'échec contrôlés

| Échec | Commande | Résultat attendu |
|---|---|---|
| Données invalides | `python -m src.validate_data data/samples/invalid_batch.csv` | `REJETE`, 5 erreurs |
| Qualité insuffisante | `python -m src.train --config configs/params_weak.yaml` puis `python -m src.quality_gate` | `REJETE` (recall 0) |
| Requête invalide | `POST /predict` avec `"type": "X"` | HTTP 422 |
| Dérive | `python -m src.simulate_traffic --scenario canicule` puis `python -m src.drift_report --nom canicule` | `DERIVE_DETECTEE`, alerte `DeriveDonnees` |
| Capteur défaillant | `python -m src.simulate_traffic --scenario capteur` | alerte `TauxRejetsEleve` |
| API indisponible | `docker compose stop api` | alerte `ApiIndisponible` |
| Refus de promotion | réentraîner sans changement puis `python -m src.promote promote` | `REFUSEE` (pas de gain) |
| Rollback | `python -m src.promote rollback --motif "..."` | `production` revient à `previous_production` |

### Après un changement de version en production

```bash
python -m src.promote status
python -m src.export_model
docker compose up --build -d api
curl http://localhost:8000/health
```

### Feedback terrain

```bash
python -m src.simulate_traffic --scenario stable --n 600 --feedback
python -m src.feedback_report --nom v2
```

---

## Arborescence

```
.
├── .github/workflows/ci.yml      CI : pipeline complet, tests, règles d'alerte, image Docker à chaque push
├── configs/
│   ├── params.yaml               paramètres (données, modèle, coûts métier, seuils de la quality gate)
│   └── params_weak.yaml          modèle volontairement faible (cas d'échec de la gate)
├── data/
│   ├── raw/ai4i2020.csv          données brutes, jamais modifiées
│   ├── processed/                train.csv / test.csv (générés, empreintes dans le manifeste)
│   ├── samples/invalid_batch.csv lot invalide pour la démonstration
│   └── predictions/              journaux de prédictions et de feedback (non versionnés)
├── docs/
│   ├── cadrage.md                besoin métier, objectif ML, coûts, protocole, critères, risques
│   ├── cycle_de_vie.md           alias du registre, règles de promotion et de rollback, feedback
│   ├── runbook.md                alertes, seuils et décisions opérationnelles
│   └── preuves/                  captures (MLflow, API, CI, Grafana, Prometheus)
├── models/production/            modèle exporté depuis le registre (généré, non versionné)
├── monitoring/
│   ├── prometheus.yml            collecte des métriques de l'API
│   ├── alerts.yml                5 règles d'alerte, chacune avec sa décision
│   └── grafana/                  source de données et tableau de bord chargés automatiquement
├── reports/                      preuves JSON : validation, manifeste, métriques, gate, décisions, dérive, feedback
├── src/
│   ├── validate_data.py          contrat de données (pandera) et rapport ACCEPTE / REJETE
│   ├── prepare_data.py           retrait des colonnes de fuite, découpage stratifié, empreintes SHA-256
│   ├── features.py               variables métier (écart de température, puissance, usure × couple)
│   ├── train.py                  entraînement suivi dans MLflow, seuil fixe ou optimisé sur le coût
│   ├── quality_gate.py           seuils d'acceptation et comparaison à la production
│   ├── promote.py                promotion, rollback, état du registre, journal des décisions
│   ├── export_model.py           export du modèle @production et des données de référence
│   ├── api.py                    API FastAPI : prédiction, feedback, métriques
│   ├── drift.py                  dérive PSI et test de Kolmogorov-Smirnov
│   ├── drift_report.py           rapport de dérive et décision
│   ├── simulate_traffic.py       trafic stable, canicule ou capteur défaillant, avec ou sans feedback
│   └── feedback_report.py        performance réelle à partir du feedback
├── tests/                        tests de l'API, du feedback, des métriques et de la dérive
├── Dockerfile                    image de l'API (Python 3.14, utilisateur non root, healthcheck)
├── docker-compose.yml            API + Prometheus + Grafana
├── run_pipeline.sh               commande unique
├── requirements.txt              dépendances directes
└── requirements-lock.txt         versions exactes (reproductibilité)
```

---

## Reproductibilité et traçabilité

- **Données** : empreintes SHA-256 du fichier brut et des jeux train/test dans `reports/data_manifest.json`,
  vérifiées à chaque exécution de la CI (`git diff --exit-code`). `.gitattributes` fige les fins de ligne
  pour obtenir les mêmes empreintes sous Windows et Linux.
- **Code** : chaque run MLflow porte le commit Git (`git_commit`).
- **Paramètres et métriques** : enregistrés dans MLflow et dans `reports/`.
- **Environnement** : `requirements-lock.txt` et image Docker construite à partir des mêmes versions.
- **Décisions** : `reports/decisions.jsonl` (promotions, refus, rollbacks, avec motif et date).

## Limites et fonctionnalités simulées

- Le **trafic** et le **feedback terrain** sont simulés à partir du jeu de test (`src/simulate_traffic.py`) ;
  il n'y a pas d'atelier réel.
- Le **scénario canicule** est une dérive synthétique (+5 K sur les deux températures).
- Le registre MLflow est **local** (`mlflow.db`, non versionné) : la CI en recrée un à chaque exécution.
- Les alertes `LatenceElevee` et `TauxInterventionAnormal` sont configurées mais n'ont pas été déclenchées
  pendant les démonstrations.
- Pas d'envoi de notifications (Alertmanager hors périmètre) : les alertes sont visibles dans Prometheus.
- Le feedback disponible reste petit (26 pannes sur 600 retours) : les écarts de performance réelle sont à
  interpréter avec prudence.

## Équipe

| Membre | Compte GitHub |
|---|---|
| Nizar Ben Ayad | NizarBenAyad |
| Issam Bourhim | Issam1iss |
