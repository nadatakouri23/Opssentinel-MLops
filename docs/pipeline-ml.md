# Pipeline ML : valider, entraîner un challenger, le comparer au champion

Ce pipeline répond à la question « un nouveau modèle ferait-il mieux que celui en production ? ». Il **ne promeut
rien** : il rend un verdict (éligible ou non) et le trace dans MLflow sur DagsHub. La promotion, avec approbation
humaine, est une étape séparée (partie 5c).

## Déclenchement

À la main seulement, et seulement depuis la branche `main`. Rien ne le lance automatiquement : le service de dérive
(voir [derive.md](derive.md)) écrit une *recommandation*, c'est vous qui décidez.

```
python scripts/lancer_pipeline_ml.py
```

Le script affiche la dernière recommandation de dérive, puis demande « oui » avant de lancer
`gh workflow run pipeline-ml.yml --ref main`. Il n'utilise aucun jeton : c'est la connexion de `gh` (`gh auth login`)
qui sert. On peut aussi lancer le workflow depuis l'onglet Actions de GitHub. Le résultat s'affiche dans le résumé
du run et dans MLflow (expérience `opssentinel-pipeline-ml`).

## Les trois étapes

| Étape | Ce qu'elle fait | Si elle échoue |
|---|---|---|
| 1. Données | `dvc pull` limité à `dataset_v2.parquet` et son manifeste (jamais les données brutes, ni le jeu externe, ni les sessions de démonstration) ; `validate_data.py` ; test des colonnes attendues (dépend du manifeste : sauté dans le CI, il doit ici vraiment tourner) | le pipeline s'arrête |
| 2. Entraînement | régression logistique et forêt aléatoire ; hyperparamètres et seuil choisis sur **val** (comme `train_baseline.py`) ; contrôle de reproductibilité ; le challenger est le candidat à la meilleure PR-AUC de val, enregistré comme run MLflow (sans entrer dans le registre) | le pipeline s'arrête |
| 3. Comparaison | champion (alias `champion` du registre) et challenger évalués sur le **même** val ; test de scénario ; compatibilité avec l'API ; verdict | erreur technique seulement : un verdict « non éligible » est un résultat normal |

`test`, `--final`, la session externe et les sessions `demo-…` ne sont jamais lus.

## Validation des données (`scripts/validate_data.py`)

18 contrôles (liste dans `src/validation/data_checks.py`) : empreinte du fichier, colonnes et types, nombre de lignes et
lignes par split et par type (comparées au manifeste), aucune valeur infinie, **taux de valeurs manquantes de chaque
colonne**, splits `train`/`val`/`test` seulement, aucune session de démonstration ni externe, étiquettes valides, les
deux classes dans train et val, aucune feature entièrement vide dans train, **aucun incident et aucun segment dans deux
splits**, pas d'epoch en double, contrôles internes du manifeste.

Deux choix à connaître :

- **Les valeurs manquantes ne sont pas interdites.** dataset_v2 en contient environ 4 % : ce sont des mesures absentes,
  normales. On vérifie que le taux de chaque colonne est celui du *profil* (± 0,5 point). Le manifeste ne contient pas
  ces taux : le profil est un petit fichier JSON versionné (`src/validation/profiles/dataset_v2.profile.json`), créé une
  seule fois par `validate_data.py --write-profile` à partir du jeu dont l'empreinte est contrôlée, et jamais écrasé.
- **La fuite se contrôle sur les incidents et les segments, pas sur les sessions** : une même campagne a volontairement
  des incidents dans plusieurs splits.

### Pourquoi pas Deepchecks ?

Le cours utilise Deepchecks pour valider les données. Il a été remplacé ici par un `validate_data.py` maison parce que
(1) Deepchecks n'a pas été testé avec pandas 3, que l'API et l'entraînement utilisent déjà (Evidently, lui, ne s'importe
pas avec pandas 3.1, ce qui a obligé à une image séparée pour la dérive : même risque à éviter), (2) c'est une
bibliothèque lourde à installer à chaque run pour une dizaine de contrôles, et (3) nos règles sont propres au projet
(incidents, segments, manifeste) et se testent mieux écrites directement, chacune avec un test qui échoue quand on
la viole.

## Reproductibilité

Sur le même jeu de données que le champion, la régression logistique réentraînée doit **retrouver** ses résultats :
mêmes features, même seuil (à `1e-6` près) et même PR-AUC de val (à `1e-4` près, la valeur du registre est arrondie à
4 décimales : 0,898 sur dataset_v2). Sinon l'étape 2 échoue avec un message qui dit ce qui diffère : quelque chose a
changé (bibliothèque, graine, code ou données) et comparer deux modèles n'aurait plus de sens. Si le champion n'est pas
une régression logistique apprise sur ce même jeu, le contrôle est déclaré « non applicable » (et le dit), sans bloquer.

## Les quatre conditions de promotion

Constantes visibles dans `src/training/pipeline.py`, jamais modifiées en douce :

1. PR-AUC de val du challenger ≥ celle du champion **+ 0,01**.
2. Fausses alarmes par heure du challenger ≤ celles du champion.
3. **Test de scénario** sur val : au moins 10 incidents détectés sur 12 (même proportion si le nombre change) et au
   plus 6 fausses alarmes par heure de fonctionnement normal.
4. **Compatible avec l'API** : configuration acceptée par `check_config`, modèle rechargé depuis MLflow qui redonne
   exactement les mêmes scores et le même seuil qu'à l'entraînement, scores finis (`LoadedModel.score`).

Un challenger est « éligible » seulement si les quatre sont réunies.

## Résultat attendu sur dataset_v2

Rien n'est promu : le champion a été appris sur ces mêmes données. En local, la forêt aléatoire obtient une meilleure
PR-AUC (0,919 contre 0,898, condition 1 réussie) mais 4,1 fausses alarmes par heure contre 1,4 pour le champion
(condition 2 ratée) : verdict « non éligible ». C'est le comportement voulu, et une preuve que la comparaison peut dire non.

## Ce qu'il faut configurer une seule fois dans GitHub

Settings > Secrets and variables > Actions > New repository secret, à saisir vous-même :

- `DAGSHUB_USERNAME` : votre nom d'utilisateur DagsHub ;
- `DAGSHUB_TOKEN` : un jeton DagsHub.

Ils servent à lire les données (DVC) et à tracer dans MLflow. Ils ne sont écrits dans aucun fichier du dépôt ; les
identifiants DVC vont dans `.dvc/config.local` sur le runner, détruit à la fin du run. L'environnement `production`
(approbation humaine) sera créé avec la partie 5c.

## Limites

- Un seul val (12 incidents) : un écart de 1 incident pèse 8 points. Le verdict est une aide à la décision, pas une preuve.
- Les fausses alarmes par heure sont mesurées sur les périodes normales de val, avec le profil de charge de la campagne.
- Le challenger est choisi et son seuil réglé sur le même val que la comparaison : la comparaison est équitable entre
  champion et challenger, mais le val n'est plus « vierge ». La confirmation finale reste hors de ce pipeline.
- Réentraîner sur dataset_v2 ne corrige pas une dérive : il faut de nouvelles données étiquetées (partie 5c).

## Fichiers

| Fichier | Rôle |
|---|---|
| `.github/workflows/pipeline-ml.yml` | les trois étapes (déclenchement manuel, branche `main`) |
| `scripts/validate_data.py`, `src/validation/` | validation des données et profil de référence |
| `scripts/train_challenger.py` | étape 2 |
| `scripts/compare_models.py` | étape 3 : verdict et rapport |
| `src/training/pipeline.py` | préparation, candidats, reproductibilité, règles de décision |
| `scripts/lancer_pipeline_ml.py` | lancement confirmé par `gh workflow run` |
| `requirements-pipeline.txt` | dépendances du pipeline (versions figées) |
| `tests/test_pipeline_ml.py`, `tests/test_validate_data.py` | tests, dont les règles de décision et les garde-fous du workflow |
