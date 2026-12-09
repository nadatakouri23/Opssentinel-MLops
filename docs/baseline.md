# Baseline de détection d'anomalies

Script : `python scripts/train_baseline.py` (`--no-mlflow` pour développer sur `val` seulement ; `--final` pour le run officiel, qui évalue `test` et enregistre tout dans MLflow ; `--final --external` pour l'examen final, passé une seule fois).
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
4. **random_forest** (ajouté avant l'examen final) : 300 arbres, classes équilibrées ; `min_samples_leaf = 1` choisi sur le PR-AUC de `val`.

## Résultats (test, run officiel)

| Modèle | PR-AUC | Précision | Rappel | F1 | Fausses détections (lignes normales) | Fausses alarmes / heure |
|---|---|---|---|---|---|---|
| reference_latence | 0,653 | 0,542 | 0,566 | 0,554 | 22 % | 14,6 |
| isolation_forest | 0,664 | 0,486 | 0,578 | 0,528 | 28 % | 27,8 |
| **regression_logistique** | **0,880** | **0,880** | **0,795** | **0,835** | **5 %** | **4,0** |
| random_forest | 0,877 | 0,766 | 0,839 | 0,801 | 12 % | 13,2 |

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

## Examen final : session jamais vue (`test_externe`)

Campagne `mixed-20261208T005233Z` (30 incidents, plan dans `configs/campaign_mixed.yaml`). Mêmes modèles, mêmes features
et mêmes seuils (appris sur `dataset_v2`). **Passé une seule fois** ; détail par incident dans `examen_final.json`,
figure `figures/fig09_examen_final.png`.

| Modèle | PR-AUC | Précision | Rappel | F1 | Fausses détections (lignes normales) | Fausses alarmes / heure | Incidents détectés |
|---|---|---|---|---|---|---|---|
| reference_latence | 0,697 | 0,590 | 0,458 | 0,516 | 23 % | 17,4 | 26 / 30 |
| isolation_forest | 0,765 | 0,898 | 0,425 | 0,577 | 3 % | 1,5 | 22 / 30 |
| **regression_logistique** | **0,908** | **0,951** | **0,717** | **0,817** | **3 %** | **3,6** | **30 / 30** |
| random_forest | 0,896 | 0,911 | 0,727 | 0,809 | 5 % | 6,5 | 30 / 30 |

Par type : part des lignes d'incident en alarme / incidents détectés.

| Type | regression_logistique | random_forest |
|---|---|---|
| cpu | 78 % · 5/5 | 83 % · 5/5 |
| pause | 88 % · 5/5 | 93 % · 5/5 |
| stop | 86 % · 5/5 | 94 % · 5/5 |
| spike | 43 % · 8/8 | 54 % · 8/8 |
| memory_leak | 83 % · 7/7 | 72 % · 7/7 |

### Lecture

- Les deux modèles supervisés **gardent leur niveau** sur une session inconnue (PR-AUC proche de celui de `test`).
- **Choix du modèle** : le critère fixé avant l'examen (PR-AUC de `val`) désignait `random_forest` (0,919 contre 0,898).
  La régression logistique a moins de fausses alarmes sur `val` (1,4 contre 4,1 par heure), sur `test` et sur la session
  externe. La retenir à la place est un choix fait **après** avoir vu l'examen : son score externe est alors
  légèrement optimiste. L'écart de PR-AUC entre les deux est faible.
- `spike` reste le point faible (environ la moitié des lignes en alarme, mais chaque pic est détecté).
- **Limites** : même PC, même application, même profil de charge. Ce n'est pas la preuve que le modèle marcherait
  ailleurs. 3,6 fausses alarmes par heure restent beaucoup pour une vraie exploitation.
