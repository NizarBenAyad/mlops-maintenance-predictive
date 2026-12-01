# Cadrage métier — Maintenance prédictive

## 1. Problème métier
Dans une usine, une panne machine imprévue arrête la production, entraîne des réparations
urgentes et des retards de livraison. Le responsable maintenance veut savoir **à l'avance**
quelles machines risquent de tomber en panne pour planifier une intervention préventive.

## 2. Décision prédictive
- **Question** : cette machine va-t-elle tomber en panne ?
- **Utilisateur** : le responsable maintenance.
- **Action** : si le risque prédit dépasse le seuil, une intervention préventive est planifiée.

## 3. Objectif ML
- **Type** : classification binaire.
- **Cible** : `Machine failure` (1 = panne, 0 = pas de panne).
- **Variables d'entrée** : `Type`, `Air temperature [K]`, `Process temperature [K]`,
  `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.

## 4. Données
- **Source** : UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset
  (données synthétiques publiques reflétant une maintenance industrielle réelle).
- **Taille** : 10 000 lignes, 14 colonnes.
- **Déséquilibre** : environ 3,4 % de pannes.
- **Dictionnaire de données** : `docs/preuves/dictionnaire_donnees.png`.
- **Particularité détectée** : le fichier contient un marqueur BOM UTF-8 → lecture en `utf-8-sig`.

### Colonnes exclues et pourquoi
| Colonne | Raison |
|---|---|
| `UDI`, `Product ID` | Identifiants, aucune valeur prédictive. |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | **Fuite de données** : ils décrivent le type de panne, donc ne sont connus qu'*après* la panne. |

## 5. Coûts des erreurs (hypothèses)
| Erreur | Conséquence | Coût estimé |
|---|---|---|
| Faux négatif (panne non détectée) | Arrêt de production, réparation urgente | 10 000 € |
| Faux positif (alerte inutile) | Intervention préventive inutile | 500 € |

→ Une panne ratée coûte **20 fois plus** qu'une fausse alerte : on privilégie le **recall**,
tout en gardant une précision acceptable pour ne pas surcharger l'équipe de maintenance.

## 6. Protocole d'évaluation (fixé AVANT l'entraînement)
- Découpage **stratifié 80 % entraînement / 20 % test**, graine aléatoire fixée (`42`).
- Le jeu de test est figé et n'est **jamais** utilisé pour choisir les paramètres.
- Baseline : modèle qui prédit toujours « pas de panne » (exactitude ≈ 96,6 %, recall = 0).

## 7. Critères de succès (quality gate)
Un modèle est **accepté** seulement si, sur le jeu de test :
| Métrique | Seuil |
|---|---|
| Recall (classe panne) | ≥ 0,70 |
| Précision (classe panne) | ≥ 0,50 |
| ROC-AUC | ≥ 0,90 |
| Comparaison | Pas moins bon que le modèle en production actuel |

## 8. Contraintes
- Modèle entraînable localement en quelques minutes (pas de deep learning).
- Temps de réponse de l'API < 200 ms.
- Exécution locale avec Docker, pas de cloud payant.

## 9. Risques
| Risque | Mesure prévue |
|---|---|
| Fuite de données | Exclusion des colonnes de type de panne, contrôle automatique. |
| Déséquilibre des classes | Pondération des classes, métriques adaptées. |
| Dérive des capteurs (canicule, usure) | Monitoring de dérive et alertes. |
| Données invalides envoyées à l'API | Validation du schéma, rejet avec message d'erreur. |
| Mauvais modèle mis en production | Quality gate et rollback vers la version précédente. |