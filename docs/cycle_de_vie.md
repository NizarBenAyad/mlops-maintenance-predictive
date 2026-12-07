# Cycle de vie du modèle

## Alias du registre MLflow

| Alias | Rôle |
|---|---|
| `challenger` | Modèle qui a passé la quality gate, en attente de décision |
| `production` | Modèle servi par l'API (exporté dans `models/production/`) |
| `previous_production` | Version précédente, conservée pour le rollback |

## Règles de décision

1. **Quality gate** (`src/quality_gate.py`) : recall ≥ 0,70, précision ≥ 0,50, ROC-AUC ≥ 0,90,
   recall ≥ recall de la production − 0,02. Sinon le modèle n'entre pas dans le registre.
2. **Promotion** (`src/promote.py promote`) : le challenger ne remplace la production que si son
   **coût métier est strictement inférieur**. Un modèle équivalent n'est pas promu (pas de changement
   sans gain, ce qui évite des déploiements inutiles).
3. **Rollback** (`src/promote.py rollback`) : la production revient à `previous_production`,
   la version retirée reçoit un tag `rollback` avec le motif.
4. Chaque décision est datée et motivée dans `reports/decisions.jsonl`.

## Boucle de feedback

1. L'API enregistre chaque prédiction (`data/predictions/predictions.jsonl`).
2. L'atelier renvoie le résultat réel via `POST /feedback` (`prediction_id`, `panne_reelle`).
3. `src/feedback_report.py` relie prédictions et retours, calcule la performance **réelle**
   (recall, précision, coût pour 1000 machines) et la compare à l'évaluation hors ligne.
4. Décision : `CONFORME` (aucune action) ou `PERFORMANCE_DEGRADEE` (réentraînement, rollback si critique).

## Amélioration continue : seuil optimisé sur le coût métier

Le seuil de décision peut être fixé (`threshold: 0.5`) ou choisi automatiquement (`threshold: auto`) :
validation croisée à 5 plis **sur le jeu d'entraînement uniquement** (aucune fuite vers le test),
recherche du seuil qui minimise le coût métier tout en gardant une précision ≥ 0,55.

## Commandes après un changement de production

```bash
python -m src.export_model
docker compose up --build -d api
curl http://localhost:8000/health
```
