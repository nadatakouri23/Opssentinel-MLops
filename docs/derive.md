# Détection de dérive

La **dérive** (*data drift*) est le moment où les données en production ne ressemblent plus à celles de l'entraînement :
le modèle peut alors se tromper sans que personne ne le voie. Ce document décrit comment OpsSentinel la mesure, ce que le
chiffre veut dire, et ce qu'on fait quand elle se déclenche.

```
Prometheus (60 dernières min)  ->  features (code de l'entraînement)  ->  sans les périodes d'alarme
        -> Evidently : chaque feature, comparée à la référence  ->  part de features en dérive
        -> métriques Prometheus -> tableau de bord Grafana + alerte « Dérive détectée »
        -> rapport HTML + reports/drift/derniere_recommandation.json
```

> **La dérive recommande, elle ne déclenche rien.** Réentraîner sur les mêmes données ne changerait rien au modèle : il faut
> d'abord de nouvelles données étiquetées (voir « Que faire quand l'alerte se déclenche »). Aucun jeton, aucun lancement
> automatique du pipeline.

## Ce qui est comparé

| | Contenu |
|---|---|
| **Référence** | Les lignes **normales du train** de `dataset_v2` (`split == train` et `y_anomaly == 0`) : 1 441 lignes, avec les 63 features du modèle champion. Jamais val, test, `test_externe` ni une session `demo-…`. |
| **Données récentes** | Les features des **60 dernières minutes**, calculées en direct avec le code de l'entraînement (`src/features`). Les trous de mesure coupent les segments et les 60 s qui suivent sont écartées, comme dans `dataset_v2`. |
| **Retirées** | Les **périodes d'alarme** (début à fin + 2 min, d'après `GET /alarmes`) : sans cela, une panne passerait pour de la dérive. |
| **Minimum** | 200 lignes récentes. En dessous, aucun calcul : la part de dérive passe à NaN (jamais 0, jamais un chiffre inventé). |

## Le seuil

**30 % des features**, la valeur du cours : pour 63 features, c'est **19 features** (19/63 = 30,2 % ; 18/63 = 28,6 % ne déclenche rien).
La règle d'alerte exige ce seuil sur **2 calculs de suite** (15 min d'intervalle, règle sur 20 min).

Par feature, le test est la **distance de Wasserstein normalisée** (l'écart entre les deux distributions, en écarts-types de la
référence), avec le seuil **0,25** : une feature est « en dérive » quand sa distribution s'est décalée d'au moins un quart d'écart-type.

### Pourquoi 0,25 et pas le réglage par défaut d'Evidently

Evidently choisit seul la méthode et le seuil (0,10 pour la distance de Wasserstein dès 1 000 lignes de référence ; Kolmogorov-Smirnov
sinon). Sur nos données, ce réglage **classe 63 % des features en dérive** quand on compare de simples lignes normales de validation à
la référence d'entraînement : l'alerte serait toujours allumée. Le seuil a donc été choisi sur **train-normal contre val-normal**
(`scripts/calibrate_drift.py`, qui reproduit le tableau) :

| Seuil de distance | Part en dérive, val normal (526 lignes) | Pire cas, 5 sous-échantillons de 240 lignes |
|---|---|---|
| 0,10 (défaut Evidently) | 63 % | 75 % |
| 0,15 | 25 % | 38 % |
| 0,20 | 5 % | 16 % |
| **0,25 (retenu)** | **3 %** | **5 %** |
| 0,30 | 0 % | 0 % |

0,25 laisse environ 25 points de marge sous les 30 %, et détecte encore un décalage d'un quart d'écart-type. Le test K-S a été écarté pour
la même raison (23 features sur 63 sur ces données normales). Le seuil de **30 %** n'est pas réglé : c'est celui du cours.
Ce réglage n'utilise ni `test`, ni `test_externe`, ni les sessions de démonstration.

## Limites à connaître

1. **Features corrélées.** Elles dérivent ensemble : un seul changement (une machine plus lente, un autre trafic) peut en faire basculer
   20 d'un coup. 6 des 63 features sont constantes dans la référence (`err_ratio`, `err_ratio_30s`, `down_auth`, `down_image`,
   `down_persistence`, `down_recommender`) : elles ne comptent que quand elles changent (un service arrêté).
2. **Pannes exclues.** Écarter les périodes d'alarme peut masquer une dérive qui provoque justement des fausses alarmes. Le nombre
   d'alarmes par heure (journal des alarmes, `GET /alarmes`) est un second signal à regarder.
3. **Profil de charge.** Une référence collectée avec 5 à 20 utilisateurs Locust variables, comparée à une charge fixe, peut sembler
   « dériver » : le rapport dit quelles features bougent, ce qui permet de le reconnaître.
4. **Calibration sur un seul jeu.** Le seuil a été choisi sur des données issues des mêmes campagnes que la référence : une vraie dérive
   (autre machine, autre version de TeaStore) produira des décalages bien plus grands que 0,25 écart-type.

## Pourquoi une image séparée

Evidently 0.7.23 (dernière version au moment de l'écriture) **ne s'importe pas avec pandas 3**, celui de l'API (`requirements.txt`). Le
service de dérive a donc son propre environnement (`requirements-drift.txt`, pandas 2.3.3) et sa propre image
(`docker/drift/Dockerfile`) ; l'image de l'API, publiée sur GHCR, n'en est pas alourdie. Pour que cela reste sûr, le calcul des features est
**le même code** et un test (`tests/test_features_golden.py`, joué dans les deux environnements du CI) vérifie qu'il donne les mêmes
valeurs avec les deux versions de pandas ; le contrôle complet sur `dataset_v2` (4 165 lignes × 85 features) a donné des résultats
identiques bit à bit entre pandas 3.1.0 et 2.3.3.

## Mise en service (chez toi)

```powershell
# 1. Construire la référence (une fois, et après chaque changement de modèle champion ou de dataset).
#    Registre local par défaut (aucun secret) ; --tracking-uri pour un autre registre.
python scripts/build_drift_reference.py

# 2. Lancer le service (profil « drift » : il ne démarre pas avec un simple `up -d`).
docker compose -f docker/monitoring/docker-compose.yml --profile drift up -d --build --no-deps drift

# 3. Prometheus doit relire sa configuration (nouvelle cible) ; Grafana, ses règles et son tableau de bord.
docker kill --signal=HUP prometheus
docker restart grafana-opssentinel          # le volume de données est conservé
```

Le premier calcul a lieu au démarrage, puis toutes les 15 minutes. Sans TeaStore ni Locust, il répond « données insuffisantes » :
c'est normal. Arrêt : `docker compose -f docker/monitoring/docker-compose.yml --profile drift stop drift`.

### Où voir le résultat

- **Grafana**, tableau de bord « OpsSentinel - Modèle », section du bas : part de features en dérive (rouge à partir de 30 %), nombre de
  features, lignes utilisées, âge du dernier calcul, courbe et calculs par statut. Règle d'alerte : *Alerting > Alert rules > Dérive détectée*
  (aucune notification n'est configurée).
- **`reports/drift/latest.html`** : le rapport Evidently du dernier calcul (environ 8 Mo). Une archive compressée
  `derive_<date>.html.gz` est gardée quand une dérive est détectée, ou une fois par heure ; au plus 150 archives et 30 jours.
- **`reports/drift/derniere_recommandation.json`** : le résumé du dernier calcul (part, features en dérive, lignes, rapport, texte de recommandation).

### Métriques (job Prometheus `opssentinel-drift`, port 9650)

| Métrique | Sens |
|---|---|
| `opssentinel_drift_share` | Part de features en dérive (0 à 1) ; NaN si le dernier calcul est impossible |
| `opssentinel_drift_features` | Nombre de features en dérive |
| `opssentinel_drift_features_total` | Nombre de features surveillées (63) |
| `opssentinel_drift_rows_current` | Lignes récentes utilisées (hors périodes d'alarme) |
| `opssentinel_drift_last_run_timestamp_seconds` | Heure du dernier calcul réussi |
| `opssentinel_drift_runs_total{statut}` | Calculs par statut : `ok`, `donnees_insuffisantes`, `prometheus_indisponible`, `erreur_interne` |

## Que faire quand l'alerte se déclenche

1. Ouvrir `reports/drift/latest.html` : **quelles features** dérivent, et de combien ? Est-ce un changement voulu (autre charge, autre machine) ?
2. Si c'est une vraie dérive, le modèle actuel n'est plus fiable : réentraîner **sur les mêmes données ne changerait rien**. La suite
   (partie 5b/5c d'OPS-22) : une **nouvelle campagne étiquetée** (`scripts/run_campaign.py`), un **`dataset_v4`** (`dataset_v2` + la
   nouvelle campagne, nouveau fichier, jamais d'écrasement), puis le **pipeline ML** (`gh workflow run`, lancé par toi) qui compare le
   challenger au champion et ne promeut qu'avec ton approbation.
3. Jamais `test_externe` ni les sessions `demo-…` dans ces données.

## Fichiers

| Fichier | Rôle |
|---|---|
| `src/monitoring/drift_data.py` | Référence, données récentes, exclusion des alarmes, seuil (sans Evidently) |
| `src/monitoring/drift.py` | Calcul Evidently (importé seulement à l'exécution) |
| `src/monitoring/drift_service.py` | Service : boucle, métriques, rapports, recommandation |
| `scripts/build_drift_reference.py` | Construit la référence à partir de `dataset_v2` |
| `scripts/calibrate_drift.py` | Reproduit le choix du seuil de distance |
| `docker/drift/Dockerfile`, `requirements-drift.txt` | Image et dépendances du service |
