# Baseline de détection d'anomalies

Script : `python scripts/train_baseline.py` (`--no-mlflow` pour développer sur `val` seulement ; `--final` pour le run officiel, qui évalue `test` une seule fois et enregistre tout dans MLflow).
Données : `data/processed/dataset_v2.parquet` (lecture seule). Suivi : `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db` puis http://localhost:5000 (le dossier `mlruns/` est ignoré par git).

## Ce que la baseline applique de l'EDA

| Conclusion de l'EDA | Ce que fait le script |
|---|---|
| Pas de niveaux absolus (effet de campagne) | Chaque mesure est comparée à la médiane des **60 s précédentes** du même segment (`dev_*`) et sa **pente sur 30 s** est calculée (`slope_*`, en %/min). Aucun niveau brut n'entre dans le modèle. |
| Tenir compte de la charge | `dev_load` et `slope_load` (depuis `rps_product`), et pour CPU et réseau la variation **par requête** (`adj_*`), qui retire l'effet du nombre d'utilisateurs. |
| Supprimer les doublons corrélés | Réseau émis écarté (identique au réseau reçu), pages `rps` remplacées par la charge, puis tout ce qui est corrélé à plus de **0,95** avec une feature déjà gardée (corrélation calculée sur le train). 85 features construites, **63 gardées**. La liste des retirées et la raison sont dans MLflow (`features.json`). |
| Pas d'indicateur « err absent » | `err_ratio` = erreurs / requêtes. Une série absente compte **0 erreur** (aucune erreur vue). Aucun indicateur d'absence. |
| Évaluation par type et par incident | Rappel par type, AUC type-contre-normal, incident détecté ou non, délai, fausses alarmes par heure. |

Choix à connaître :
- **`down_<service>`** (1 si les mesures du service sont absentes) est conservé : c'est un signal d'infrastructure réel (service arrêté), toujours à 0 en normal. `down_webui`, `down_db` et `down_registry` sont constants à 0 dans le train (aucun `stop` de ces services en train) et donc retirés : **le modèle ne peut pas utiliser l'arrêt de `webui` comme signal**.
- **Une alarme** = au moins 3 lignes consécutives (15 s) au-dessus du seuil. Un incident est « détecté » s'il contient une alarme. Une **fausse alarme** est une alarme entièrement en période normale.
- Les 30 premières secondes de chaque segment n'ont pas assez d'historique : 480 lignes sur 4 165 ne sont pas utilisées (aucune ligne d'incident perdue).
- Seuil choisi sur `val` (maximum du F1), jamais sur `test`.

## Modèles

1. **reference_latence** : règle sans apprentissage (pire variation de latence p95 parmi les 9 pages). Sert de plancher.
2. **isolation_forest** : appris sur les lignes **normales** du train seulement (300 arbres).
3. **regression_logistique** : apprise sur le train avec classes équilibrées ; `C = 1` choisi sur le PR-AUC de `val`.

## Résultats (test, run officiel)

| Modèle | PR-AUC | Précision | Rappel | F1 | Fausses détections (lignes normales) | Fausses alarmes / heure |
|---|---|---|---|---|---|---|
| reference_latence | 0,653 | 0,542 | 0,566 | 0,554 | 22 % | 14,6 |
| isolation_forest | 0,664 | 0,486 | 0,578 | 0,528 | 28 % | 27,8 |
| **regression_logistique** | **0,880** | **0,880** | **0,795** | **0,835** | **5 %** | **4,0** |

Par type, régression logistique (test) : part des lignes d'incident en alarme / incidents détectés / délai médian.

| Type | Lignes en alarme | Détectés | Délai médian |
|---|---|---|---|
| cpu | 70 % | 3 / 3 | 5 s |
| pause | 84 % | 3 / 3 | 10 s |
| stop | 82 % | 3 / 3 | 10 s |
| spike | 52 % | 1 / 1 | 0 s |
| memory_leak | 95 % | 2 / 2 | 15 s |

## Comment lire ces résultats (limites)

- **La détection « par incident » ne distingue presque pas les modèles** : même la règle de latence trouve 3 lignes d'alarme consécutives dans chaque incident, simplement parce qu'elle déclenche beaucoup (14,6 fausses alarmes par heure). Il faut toujours la lire avec les fausses alarmes par heure.
- **`spike` : 1 incident en test, `memory_leak` : 2.** Un seul incident mal ou bien détecté change tout. `spike` est le point faible (52 % des lignes, AUC 0,64).
- **`isolation_forest` ne détecte aucune fuite (0 / 2)** et déclenche trop en période normale : la fuite touche une seule mesure parmi 63, noyée sans apprentissage supervisé.
- **Diagnostic de campagne** : retrouver la campagne mémoire à partir de lignes **normales** donne une AUC de 0,98 avec les niveaux bruts, et 0,62 avec les features retenues. L'effet de campagne est **réduit mais pas supprimé** (0,5 serait l'absence totale).
- **`memory_leak` dans sa campagne** : la régression logistique garde 0 % de fausses détections sur les lignes normales de la campagne mémoire et détecte 95 % des lignes de fuite (AUC 0,98). Mais il n'y a que 2 incidents de fuite en test, tous de la même campagne : seule une autre session peut confirmer ce résultat.
- **Aucun réglage sur le test** : les résultats du test sont identiques entre les deux exécutions du script (la première s'est arrêtée à l'enregistrement MLflow, corrigé ensuite sans changer le modèle).

## Mini-campagne mixte (proposition, non lancée)

`configs/campaign_mixed.yaml` : 33 incidents dans une seule session, avec du normal entre chaque.

| Type | Nombre | Détail |
|---|---|---|
| memory_leak | 10 | 5 services (dont `image`, jamais testé) x 2 rythmes (30 et 80 Mo / 15 s) |
| spike | 8 | 4 à 50 utilisateurs, 4 à 35 |
| cpu | 5 | 1 par service |
| pause | 5 | 1 par service |
| stop | 5 | 1 par service (dont `webui`, absent du train) |

Durée estimée par `python scripts/run_campaign.py configs/campaign_mixed.yaml --dry-run` : **4 h 10** (de 3 h 43 à 4 h 51), dont 10 min de chauffe et environ 2 h 40 de périodes normales. Plan aléatoire mais reproductible (graine 20261208), types entremêlés. Usage prévu : **jeu de test d'une session jamais vue** par les modèles.
