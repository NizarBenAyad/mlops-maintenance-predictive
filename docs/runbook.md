# Runbook — Alertes et décisions opérationnelles

Chaque alerte est définie dans `monitoring/alerts.yml`, évaluée par Prometheus toutes les 5 secondes
et visible dans Grafana (tableau de bord « Maintenance predictive - MLOps »).

| Alerte | Condition | Durée | Gravité | Décision |
|---|---|---|---|---|
| `ApiIndisponible` | L'API ne répond plus (`up == 0`) | 30 s | Critique | Redémarrer le conteneur ; si l'échec suit un déploiement, rollback vers `previous_production` |
| `DeriveDonnees` | PSI > 0,2 sur au moins une variable | 30 s | Avertissement | Analyser la cause avec le responsable maintenance, collecter le feedback, réentraîner, repasser la quality gate |
| `TauxRejetsEleve` | Plus de 10 % de requêtes rejetées (422) | 30 s | Avertissement | Vérifier les capteurs et le système émetteur ; ne pas toucher au modèle |
| `LatenceElevee` | Latence p95 > 200 ms | 1 min | Avertissement | Vérifier la charge du serveur, ajouter des ressources |
| `TauxInterventionAnormal` | Plus de 15 % de prédictions « intervention » | 1 min | Avertissement | Vérifier auprès de l'atelier si les pannes augmentent ; sinon suspecter le modèle et envisager un rollback |

## Justification des seuils

- **PSI 0,2** : seuil usuel de dérive significative ; en trafic stable, le PSI mesuré reste entre 0,03 et 0,09.
- **10 % de rejets** : en fonctionnement normal, aucune requête n'est rejetée.
- **200 ms** : contrainte fixée dans le cadrage (`docs/cadrage.md`).
- **15 % d'interventions** : le taux observé en trafic stable est d'environ 6,5 % (taux de panne réel : 3,4 %).

## Scénarios de démonstration

| Scénario | Commande | Alerte attendue |
|---|---|---|
| Stable | `python -m src.simulate_traffic --scenario stable` | Aucune |
| Canicule (+5 K) | `python -m src.simulate_traffic --scenario canicule` | `DeriveDonnees` |
| Capteur défaillant | `python -m src.simulate_traffic --scenario capteur` | `TauxRejetsEleve` |
| Panne de l'API | `docker compose stop api` | `ApiIndisponible` |
