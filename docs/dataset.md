# Dataset d'entraînement (`dataset_v1` et `dataset_v2`)

Construit par `python scripts/build_dataset.py` (`--dry-run` pour voir sans écrire). Ne modifie jamais
`data/raw/` et n'écrase jamais un fichier existant (changer `--name` pour une nouvelle version).

| Version | Commande | Différence |
|---|---|---|
| `dataset_v1` | `python scripts/build_dataset.py` | Noms longs issus de l'export Prometheus (`cpu_cores__webui`) |
| **`dataset_v2`** (à utiliser) | `python scripts/build_dataset.py --short-names --name dataset_v2` | **Mêmes lignes, mêmes valeurs, mêmes colonnes** ; seuls les noms des 64 features changent |

`dataset_v1` n'est pas modifié. Vérifié : colonne par colonne, valeurs, types et NaN identiques entre v1 et v2.

Sorties dans `data/processed/` (ignoré par git) :

| Fichier | Contenu |
|---|---|
| `dataset_v2.parquet` | Une ligne = 5 s. **Seulement les lignes utilisables.** |
| `dataset_v2.manifest.json` | Liste des features, paramètres, comptages, contrôles d'intégrité, correspondance des noms |
| `dataset_v2.incidents.csv` | Chaque incident : split attribué ou raison du rejet |
| `dataset_v2.excluded.csv` | Chaque intervalle exclu et sa raison |
| `dataset_v2.columns.csv` | Correspondance `ancien_nom` -> `nouveau_nom` (64 lignes) |

(`dataset_v1.*` : mêmes fichiers, sans `columns.csv`.)

## Colonnes

- **Features (64)** : liste exacte dans le manifeste (`colonnes.features`), ancien nom -> nouveau nom dans `columns.csv`.

  | Nom v2 | Ancien nom (v1) | Mesure | Unité |
  |---|---|---|---|
  | `cpu_<service>` | `cpu_cores__<service>` | CPU utilisé par le service | cœurs (1 = un cœur) |
  | `mem_<service>` | `memory_working_set_bytes__<service>` | Mémoire utilisée (working set) | **octets** |
  | `net_in_<service>` | `net_rx_bytes_per_s__<service>` | Réseau reçu | octets/s |
  | `net_out_<service>` | `net_tx_bytes_per_s__<service>` | Réseau émis | octets/s |
  | `rps_<page>` | `locust_rps__<page>` | Requêtes envoyées par Locust à la page | req/s |
  | `err_<page>` | `locust_errors_per_s__<page>` | Erreurs sur la page | err/s |
  | `lat50_<page>` | `locust_latency_p50_s__<page>` | Latence médiane | secondes |
  | `lat95_<page>` | `locust_latency_p95_s__<page>` | Latence p95 (95 % des requêtes sont plus rapides) | secondes |

  Services : `webui`, `auth`, `image`, `persistence`, `recommender`, `db`, `registry`.
  Pages : `home` (`/tools.descartes.teastore.webui/`), `login_page` (`.../login`), `login` (`/loginAction [connexion]`),
  `logout` (`.../loginAction?logout=`), `profile` (`.../profile`), `category`, `product`,
  `cart_add` (`/cartAction [ajout panier]`), `checkout` (`/cartAction [achat]`).
  Les noms courts ne changent **ni les valeurs ni les unités** (la mémoire reste en octets).
- **Étiquettes (jamais des features)** : `y_anomaly` (0/1), `y_type`, `y_service`, `y_incident_id`.
- **Méta (jamais des features)** : `timestamp`, `epoch`, `campaign_id`, `split`, `segment_id`.

## Protections contre le leakage

1. **Split par incident entier** (train/val/test, ~60/20/20 par type d'incident, réparti entre les services). Les 5 incidents du pilote vont en train.
2. **Période normale = split de l'incident qui la suit** : aucune période n'est coupée entre deux splits.
3. **Exclusions** : chauffe, trous de mesure (+ 60 s après un trou), hors campagne, et une **marge de 120 s après chaque incident**.
4. **Période normale planifiée seulement** : le journal de campagne donne la durée normale prévue avant chaque incident. Les périodes après une interruption (outils relancés à la main, charge non pilotée, erreurs Locust à 100 %) sont exclues.
5. **Incident touchant un trou ou une exclusion = rejeté en entier**, jamais à moitié.
6. **`locust_users_target` retirée** : reconstruite depuis l'étiquette pour les spikes, donc dérivée des étiquettes.
7. **Incidents `memory` exclus** (16) : leur effet est invisible dans les métriques (voir `incidents.md`). Les garder comme anomalies ajouterait du bruit d'étiquette. Option `--include-no-signal-types` pour les remettre.
8. **Aucune imputation, aucune normalisation** dans le fichier.
9. Contrôles automatiques à chaque construction : le script échoue et n'écrit rien si l'un échoue.

## Règles à respecter à l'entraînement

- Calculer normalisation, imputation et seuils sur **train seul**. Choisir hyperparamètres et seuil sur **val**. Utiliser **test** une seule fois, à la fin.
- Fenêtres glissantes : **vers le passé uniquement et à l'intérieur d'un même `segment_id`** (jamais à cheval sur deux). Segments : 55 à 430 s, donc fenêtre de 5 min impossible.
- NaN d'un service arrêté (`stop`) = signal réel. `err_*` vide ≠ 0 (la série n'existait pas encore ; 11 à 42 % de NaN selon la page). **Aucun NaN n'est rempli et aucune colonne n'est retirée** : sélection des features (plusieurs pages sont redondantes : `home`, `login_page`, `login`, `logout`, `profile` ont presque le même débit) et traitement des NaN se font à l'étape du modèle.
- Pour un détecteur non supervisé : ajuster sur les lignes `y_anomaly == 0` de `train`.

## Limites connues

- **Marge de 120 s non mesurée** : la latence est trop bruitée pour mesurer le retour à la normale (les incidents `memory`, sans effet, dépassent un seuil aussi souvent que les `stop`). Valeur choisie par prudence (2 x la plus longue fenêtre glissante) ; réglable avec `--margin`.
- **Peu d'incidents** : 58 incidents valides (spike : 4, memory_leak : 9). Les scores val/test sont très variables.
- **Une seule session et un seul profil de charge** : généralisation non démontrée.
- `memory_leak` est un processus simulé à côté de la JVM, pas une fuite de tas Java.
- `image` n'a aucun incident `memory_leak`.
- **Effet de campagne (découvert par l'EDA, `notebooks/01_eda.ipynb`)** : tous les `memory_leak` viennent de la campagne mémoire, qui n'a que 126 lignes normales en train. Le niveau « normal » change d'une campagne à l'autre (mémoire de `db` : 27 Mo en principale, 108 Mo en mémoire ; mémoire de `webui` : ~2 080 Mo contre ~1 060 Mo). Une feature comme `mem_db` sépare donc « campagne mémoire » des autres (AUC 0,97), pas « fuite » de « normal » (dans la campagne : 0,61). **À l'entraînement : comparer chaque service à sa propre base récente (variation relative, pente), évaluer `memory_leak` avec les normaux de sa campagne.**
- **`err_*` absent dépend de la campagne** (mémoire 78 %, pilote 83 à 100 %, principale 8 à 17 %, y compris en normal) : ne pas utiliser « err est absent » comme feature.
- **Figures** : `docs/figures/fig01` à `fig07` (classes, valeurs manquantes, courbes d'incidents, signature par type, boxplots, corrélations, effet de campagne).

## `dataset_v3` : ajout de la session de test final

`python scripts/build_dataset.py --short-names --name dataset_v3`

- Lignes train/val/test **identiques à `dataset_v2`** (vérifié : 4 165 lignes, mêmes valeurs, splits et segments).
- En plus, le split **`test_externe`** : campagne `mixed-20261208T005233Z`, 1 884 lignes, 30 incidents
  (cpu 5, memory_leak 7, pause 5, spike 8, stop 5).
- 3 fuites (`image`, `auth`, `webui`, 80 Mo) sautées faute de mémoire libre (1 195, 433 et 827 Mo pour 2 100 requis) :
  aucune étiquette, et le normal qui les précédait est exclu comme « hors période planifiée ».

**Verrou « test final »** (`TEST_ONLY_PREFIXES` dans `build_dataset.py`) : une campagne `mixed-…` va en entier dans
`test_externe`, jamais en train, val ou test ; le script échoue et n'écrit rien sinon.

Règles pour ce split : modèles de la baseline (train de `dataset_v2`, sha256 `46ea9b046008da80`, commit `c830387`,
seuils du `val`), **une seule évaluation**, aucun choix de seuil, de paramètres ou de features d'après le résultat.
