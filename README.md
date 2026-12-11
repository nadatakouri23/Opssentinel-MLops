<div align="center">

# OpsSentinel : AIOps & MLOps

**Détecter les incidents de microservices avant qu'un seuil ne sonne, puis en trouver la cause racine.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Licence](https://img.shields.io/badge/licence-%C3%A0%20d%C3%A9finir-lightgrey)
![Statut](https://img.shields.io/badge/statut-en%20d%C3%A9veloppement-orange)

</div>

---

## Sommaire

1. [Le problème et la solution](#1-le-problème-et-la-solution)
2. [Architecture](#2-architecture)
3. [Données](#3-données)
4. [Stack technique](#4-stack-technique)
5. [Structure du repository](#5-structure-du-repository)
6. [Démarrage rapide](#6-démarrage-rapide)
   - [Monitoring](#6-bis-monitoring)
   - [API dans Docker](#6-ter-api-dans-docker)
7. [Workflow Git](#7-workflow-git)
8. [Feuille de route](#8-feuille-de-route)
9. [Équipe](#9-équipe)
10. [Références](#10-références)

> **État du projet** : le projet est en phase d'initialisation. Les fonctionnalités
> décrites ci-dessous sont **prévues** ; aucune n'est encore livrée et aucun résultat
> n'est encore disponible.

---

## 1. Le problème et la solution

### Le problème

Les alertes à seuil fixe (« CPU > 80 % ») ratent les dégradations lentes et
génèrent de fausses alertes.

Exemple tiré du jeu public RCAEval (étudié au départ) : lors d'une panne CPU, le CPU du service
plafonne à 30 %, mais sa latence est multipliée par 10 et se propage aux services
appelants. Un seuil fixe sur le CPU ne l'aurait jamais détectée.

### La solution

OpsSentinel combine un cycle MLOps complet et un agent LLM :

1. un **détecteur d'anomalies** apprend le comportement normal de chaque service ;
2. il **détecte les incidents** lorsque ce comportement s'écarte de la normale ;
3. il **se réentraîne automatiquement** quand le comportement normal change (*drift*) ;
4. un **agent LLM enquête** et identifie la cause racine **en citant ses preuves**.

### Trois volets

| Volet | Périmètre |
|---|---|
| **MLOps** | Cycle de vie du modèle : données versionnées, entraînement tracé, registry, CI/CD, déploiement, monitoring, réentraînement |
| **AIOps** | Surveillance de systèmes informatiques : détection d'anomalies et diagnostic d'incidents sur des microservices |
| **LLMOps** | Agent de diagnostic tracé (MLflow), prompt versionné, évalué sur des incidents étiquetés, avec mesure des valeurs inventées |

---

## 2. Architecture

Architecture cible (prévue) :

```mermaid
flowchart TD
    A["Données<br/>TeaStore · Locust · pannes injectées"] --> B["Ingestion"]
    B --> C["Validation<br/>Pandera"]
    C --> D["Versioning des données<br/>DVC"]
    D --> E["Entraînement<br/>MLflow"]
    E --> F["Model registry<br/>MLflow"]
    F --> G["CI/CD<br/>GitHub Actions"]
    G --> H["API de scoring<br/>FastAPI · Docker"]
    H --> I["Monitoring<br/>Prometheus · Grafana · Evidently"]
    I --> J{"Détection<br/>de drift"}
    J -- "drift détecté" --> K["Réentraînement"]
    K -. "boucle retour" .-> E
    I --> L["Alerte"]
    L --> M["Agent de diagnostic<br/>LLM · vérifié · tracé MLflow"]
    M --> N["Rapport d'incident"]
    N --> O["Dashboards<br/>Grafana · Power BI"]
```

---

## 3. Données

Les données ne sont **pas stockées dans Git** (`data/` est ignoré). Elles sont **produites par nous** : une application de démonstration,
**TeaStore** (7 services), est soumise à une charge Locust et à des pannes injectées volontairement, pendant que Prometheus mesure
tout toutes les 5 secondes. Aucun jeu public n'entre dans le modèle actuel.

| Étape | Contenu | Où |
|---|---|---|
| **Campagnes** | Pannes injectées par `scripts/run_campaign.py` (pilote, principale, mémoire) : `stop`, `pause`, `cpu`, `memory_leak`, `spike` ; étiquettes (type, service, heures) dans `data/raw/incident_labels_v4.csv` | [docs/campaigns.md](docs/campaigns.md), [docs/incidents.md](docs/incidents.md) |
| **Export Prometheus** | 64 mesures par pas de 5 s : CPU, mémoire, réseau par service ; débit, erreurs et latences (p50, p95) par page | `data/raw/prometheus_export_*.parquet` |
| **`dataset_v2`** (jeu d'entraînement) | 4 165 lignes utilisables, 80 segments, **58 incidents** répartis par incident entier : 34 en train, 12 en val, 12 en test ; les périodes de chauffe, les trous de mesure et les 120 s après chaque incident sont exclus ; le type `memory` est exclu (aucun signal visible) | [docs/dataset.md](docs/dataset.md) |
| **`dataset_v3`** | `dataset_v2` + une campagne mixte de 30 incidents, mise à part en `test_externe` : **examen final**, jamais utilisé pour entraîner ni régler | `data/processed/dataset_v3.*` |

Garde-fous : découpage par incident (jamais au milieu), aucune imputation ni normalisation dans le fichier, contrôles automatiques
à chaque construction et au début du pipeline ML (`scripts/validate_data.py`).

> **Jeux publics envisagés au départ, non utilisés par le modèle actuel :**
> **SMD** (Server Machine Dataset, [OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly), MIT) pour le détecteur, et
> **RCAEval** (Online Boutique, [GitHub](https://github.com/phamquiluan/RCAEval), MIT) pour l'agent. Le détecteur est entraîné sur `dataset_v2`, et l'agent est
> évalué sur les incidents de val et de test de `dataset_v2`. Le script `scripts/explore_rcaeval_index.py` reste un outil d'exploration.

---

## 4. Stack technique

| Outil | Rôle | Pourquoi ce choix |
|---|---|---|
| **Pandera** | Validation des données | Schémas déclaratifs, intégrés à pandas |
| **DVC** | Versioning des données | Garde les gros fichiers hors de Git tout en les rendant reproductibles |
| **MLflow** | Suivi des expériences et model registry | Standard ouvert, un seul outil pour tracer et versionner les modèles |
| **GitHub Actions** | CI/CD | Natif au repository, gratuit à cette échelle |
| **FastAPI** | API de scoring | Léger, typé, documentation OpenAPI automatique |
| **Docker** | Conteneurisation | Environnement identique en développement et en déploiement |
| **Prometheus** | Collecte des métriques | Référence pour les métriques de services |
| **Grafana** | Dashboards techniques | S'appuie directement sur Prometheus |
| **Evidently** | Détection de drift | Rapports de dérive de données prêts à l'emploi |
| **LLM (API Claude, Ollama ou règles)** | Diagnostic de l'agent | Un seul appel par alarme, derrière une interface commune ; réponse vérifiée par du code |
| **MLflow (tracing)** | Traçage de l'agent | Même serveur que le suivi des expériences (DagsHub) ; Langfuse reste le plan B |
| **Power BI** | Dashboards de synthèse | Restitution orientée métier des incidents |

> **Choix d'exclusion** : Kubernetes et Kafka sont volontairement écartés. Ils ne sont pas
> justifiés à l'échelle de ce projet ; Docker et un traitement par lots suffisent.

---

## 5. Structure du repository

```text
Opssentinel-MLops/
├── .github/workflows/   # Pipelines CI/CD (GitHub Actions)
├── configs/             # Fichiers de configuration
├── data/
│   ├── raw/             # Données brutes téléchargées (hors Git)
│   └── processed/       # Données transformées (hors Git)
├── docker/              # Dockerfiles et configuration de conteneurs
├── docs/                # Documentation du projet
├── notebooks/           # Exploration et analyses
├── scripts/             # Scripts utilitaires (téléchargement, exploration)
├── src/
│   ├── ingestion/       # Chargement des données
│   ├── validation/      # Contrôles de qualité (Pandera)
│   ├── features/        # Construction des variables
│   ├── training/        # Entraînement et suivi (MLflow)
│   ├── serving/         # API de scoring (FastAPI)
│   ├── monitoring/      # Métriques et détection de drift
│   └── agent/           # Agent de diagnostic (LLM, vérification, traçage)
└── tests/               # Tests automatisés
```

| Dossier | Rôle |
|---|---|
| `.github/workflows/` | Pipelines d'intégration et de déploiement continus |
| `configs/` | Paramètres du projet, séparés du code |
| `data/` | Données locales, ignorées par Git (`raw/` et `processed/`) |
| `docker/` | Images et configuration de déploiement |
| `docs/` | Documentation technique et de projet |
| `notebooks/` | Notebooks d'exploration |
| `scripts/` | Scripts hors application ; construction du jeu de données, entraînement, campagnes, pipeline ML, démonstrations, agent LLM (`demo_agent.py`, `eval_agent.py`) ; `explore_rcaeval_index.py` explore l'index des cas RCAEval |
| `src/ingestion/` | Lecture et chargement des sources de données |
| `src/validation/` | Schémas et contrôles de qualité des données |
| `src/features/` | Préparation des variables pour le modèle |
| `src/training/` | Entraînement du détecteur et suivi des expériences |
| `src/serving/` | API de scoring |
| `src/monitoring/` | Monitoring et détection de drift |
| `src/agent/` | Agent LLM de diagnostic |
| `tests/` | Tests unitaires et d'intégration |

> La plupart des dossiers sont pour l'instant des squelettes vides, prêts à accueillir le code.

---

## 6. Démarrage rapide

**Prérequis** : Python 3.12 et Git.

```bash
# 1. Cloner le repository
git clone <url-du-repository>
cd Opssentinel-MLops

# 2. Créer l'environnement virtuel
python -m venv .venv

# 3. Activer l'environnement
#    Windows (PowerShell)
.venv\Scripts\Activate.ps1
#    Linux / macOS
source .venv/bin/activate

# 4. Installer les dépendances                          (à venir : requirements.txt)
pip install -r requirements.txt

# 5. Télécharger les données                            (à venir : script de téléchargement)
python scripts/download_data.py
```

| Étape | Statut |
|---|---|
| Cloner le repository, créer le `.venv` | Disponible |
| Installer les dépendances | À venir |
| Données | Produites par les campagnes sur TeaStore (voir « Données » et [docs/dataset.md](docs/dataset.md)) ; pas de téléchargement |
| Lancer l'API, l'entraînement | Voir les sections suivantes |
| Lancer l'agent de diagnostic | `python scripts/demo_agent.py --provider rules` (voir « Agent LLM de diagnostic ») |

---

## 6 bis. Monitoring

Objectif : **Prometheus est la source unique des données** (entraînement, via un export
ultérieur, et détection en direct). Rien n'est encore exporté ni entraîné à ce stade.

| Outil | Rôle |
|---|---|
| **cAdvisor** | Mesure CPU, mémoire, réseau et disque de chaque conteneur Docker |
| **`locust_prometheus.py`** | Plugin Locust : publie latence et erreurs par type de requête (sans modifier le locustfile de TeaStore) |
| **Prometheus** | Interroge les sources toutes les 5 s et stocke les séries temporelles (15 jours) |
| **Grafana** | Affiche les données ; source et tableau de bord installés automatiquement |

| Fichier | Rôle |
|---|---|
| `docker/monitoring/docker-compose.yml` | Lance cAdvisor, Prometheus, Grafana et l'API OpsSentinel (voir 6 ter) |
| `docker/monitoring/prometheus/prometheus.yml` | Liste des cibles à interroger, intervalle 5 s |
| `docker/monitoring/locust/locust_prometheus.py` | Plugin Locust (métriques sur le port 9646) |
| `docker/monitoring/grafana/provisioning/` | Déclare la source Prometheus et le dossier des tableaux de bord |
| `docker/monitoring/grafana/dashboards/opssentinel-overview.json` | Tableau de bord fourni |

> **Pourquoi un plugin plutôt que `locust_exporter` ?** Cet exporteur tiers n'a pas eu de
> version depuis mai 2023 et sa documentation ne confirme pas les percentiles par type de
> requête (ses percentiles semblent globaux). Le plugin enregistre chaque requête dans un
> histogramme Prometheus, d'où des percentiles par type de requête (précision limitée par
> les tranches de l'histogramme).

> **Docker Desktop (Windows)** : cAdvisor ne voit pas les conteneurs si l'option
> *Settings > General > Use containerd for pulling and storing images* est cochée
> (erreurs « failed to identify the read-write layer ID »). Il faut la décocher.

**Lancer**

```bash
# 1. TeaStore
docker compose -f docker/teastore/docker-compose.yml up -d
# 2. La pile de monitoring
docker compose -f docker/monitoring/docker-compose.yml up -d
# 3. Locust avec le plugin (interface sur le port 8090)
pip install locust prometheus-client
locust -f docker/teastore/locust/locustfile.py,docker/monitoring/locust/locust_prometheus.py --web-port 8090
```

> **Dans l'interface Locust**, le champ *Host* doit être
> `http://localhost:8080/tools.descartes.teastore.webui`, **sans slash final**. Avec
> `http://localhost:8080`, les pages répondent 404 et le taux d'erreurs affiche 100 %.
> Ces erreurs restent enregistrées 15 jours dans Prometheus : ne pas utiliser cette période
> pour l'entraînement.

| Service | URL | Port hôte |
|---|---|---|
| TeaStore | http://localhost:8080/tools.descartes.teastore.webui | 8080 |
| Base TeaStore | — | 3307 |
| Locust (interface) | http://localhost:8090 | 8090 |
| Métriques Locust | http://localhost:9646/metrics | 9646 |
| cAdvisor | http://localhost:8081 | 8081 |
| Prometheus | http://localhost:9090 | 9090 |
| Grafana | http://localhost:3001 (admin / admin) | 3001 |
| API OpsSentinel (Swagger : `/docs`) | http://localhost:8000 | 8000 |

> Grafana est sur **3001** et non 3000 : un Grafana local occupait déjà 3000 sur la machine.

**Requêtes PromQL de vérification** (à saisir dans Prometheus > Graph)

```promql
up                                                     # 1 = cible joignable
count by (container_label_com_docker_compose_service) (container_memory_working_set_bytes{container_label_com_docker_compose_project="teastore"})
sum by (container_label_com_docker_compose_service) (rate(container_cpu_usage_seconds_total{container_label_com_docker_compose_project="teastore"}[30s]))
sum by (name) (rate(locust_requests_total[30s]))        # requêtes/s par type (Locust lancé)
histogram_quantile(0.95, sum by (le, name) (rate(locust_request_duration_seconds_bucket[1m])))
```

---

## 6 ter. API dans Docker

L'API (`src/serving/`) lit Prometheus, calcule les features avec le même code que l'entraînement et applique le
modèle `champion` du registre MLflow. Routes : `/predict` (et `/predict?at=<epoch>` pour un instant passé),
`/live`, `/health`, `/model`, `/metrics`, et `/docs` (Swagger, avec une description de chaque route).

**Le modèle vient du registre MLflow de DagsHub** (`https://dagshub.com/nadatakouri23/Opssentinel-MLops.mlflow`,
modèle `opssentinel-anomaly-detector`, alias `champion`). L'API le télécharge au démarrage ; il faut donc internet et un
jeton DagsHub.

**Procédure** (dans cet ordre)

```bash
# 1. Créer docker/monitoring/.env à partir du modèle, puis y écrire SOI-MÊME le jeton (fichier ignoré par Git)
cp docker/monitoring/.env.example docker/monitoring/.env
# 2. Lancer la pile de monitoring avec l'API (l'image est téléchargée depuis GHCR)
docker compose -f docker/monitoring/docker-compose.yml up -d
# 3. Vérifier (le modèle met environ une minute à se charger)
curl http://localhost:8000/health
```

> Le jeton ne doit jamais être commité ni collé dans une discussion. Utiliser de préférence un **jeton DagsHub dédié
> au déploiement** (DagsHub > Settings > Tokens), qu'on peut révoquer séparément. Sans jeton valide, l'API démarre quand
> même : `/health` répond 503 et `erreur` donne la raison.

**Image de l'API (GHCR) : mise à jour et retour arrière**

> Tant que le CD n'a rien publié (avant la première fusion dans `main` après sa mise en place), `docker compose pull`
> échoue : utiliser la construction locale décrite plus bas.

À chaque fusion dans `main` dont le CI est réussi, le workflow `.github/workflows/cd.yml` construit l'image, la teste
(démarrage, utilisateur non-root, aucun secret dedans) puis la publie, **publique**, sur
`ghcr.io/nadatakouri23/opssentinel-api` avec deux étiquettes : le **sha complet du commit** (une par version, jamais
réutilisée) et `latest` (le dernier commit de `main`). L'empreinte `sha256:...` de chaque image est dans le résumé du run
(onglet *Actions*). L'image ne contient aucun jeton : le jeton DagsHub reste dans `docker/monitoring/.env`.

```bash
# Mettre à jour l'API locale avec la dernière image publiée
docker compose -f docker/monitoring/docker-compose.yml pull api
docker compose -f docker/monitoring/docker-compose.yml up -d --no-deps api
```

**Revenir à une version précédente (rollback)** : choisir le commit voulu, puis imposer son étiquette.

```bash
git log --oneline                       # repérer le commit voulu (7 premiers caractères)
git rev-parse <les 7 caractères>        # sha complet = étiquette de l'image
# écrire dans docker/monitoring/.env (ce n'est pas un secret) :   OPSSENTINEL_API_TAG=<sha complet>
docker compose -f docker/monitoring/docker-compose.yml pull api
docker compose -f docker/monitoring/docker-compose.yml up -d --no-deps api
# pour revenir à la dernière version : supprimer cette ligne du .env (ou mettre latest), puis pull + up -d
```

> **Deux retours arrière distincts.** L'étiquette de l'image ramène le **code de l'API** à une version précédente ;
> elle ne change rien au **modèle**, qui vient du registre DagsHub : pour revenir à un modèle précédent, déplacer l'alias
> `champion` vers l'ancienne version du modèle sur DagsHub. Les deux se font indépendamment.

> Une étiquette de sha n'est jamais republiée par le CD, mais GHCR n'empêche pas techniquement de la réécrire :
> l'empreinte `sha256:...` du résumé du run est l'identifiant réellement immuable
> (`docker pull ghcr.io/nadatakouri23/opssentinel-api@sha256:...`).

**Construire l'image localement** (travail sur le Dockerfile, ou avant la première publication) :

```bash
cd docker/monitoring
docker compose -f docker-compose.yml -f docker-compose.build-local.yml up -d --build --no-deps api
```

**Mode hors ligne (sans internet ni jeton)** : l'API lit une copie locale du registre.

```bash
python scripts/prepare_registry_for_docker.py            # copie corrigée de mlruns/ dans deploy/registry/
cd docker/monitoring
docker compose -f docker-compose.yml -f docker-compose.registre-local.yml up -d --no-deps api
```

> **Pourquoi cette copie ?** Le registre local `mlruns/mlflow.db` mémorise l'emplacement des modèles avec des chemins
> Windows absolus (`C:/Dev/...`), inutilisables dans un conteneur Linux. Le script ne modifie jamais `mlruns/` : il
> écrit une copie corrigée dans `deploy/registry/` (ignoré par Git, à refaire après chaque nouvel enregistrement,
> `--refresh` pour remplacer une copie existante), montée en lecture seule sur `/mlruns`.

**Copier le registre local vers DagsHub** (une seule fois, déjà fait pour les versions 1 et 2) :
`python scripts/migrate_registry_to_dagshub.py` (copie sans réentraîner, puis contrôle des scores, refuse les doublons ;
`--dry-run` et `--verify-only` disponibles). `python scripts/check_dagshub_mlflow.py` teste la compatibilité du serveur.

| Variable d'environnement | Rôle | Valeur dans Docker |
|---|---|---|
| `OPSSENTINEL_PROMETHEUS_URL` | Adresse de Prometheus | `http://prometheus:9090` |
| `OPSSENTINEL_TRACKING_URI` | Registre MLflow | DagsHub (par défaut) ; `sqlite:////mlruns/mlflow.db` en mode hors ligne |
| `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` | Identifiant et jeton DagsHub | lus dans `docker/monitoring/.env` |
| `OPSSENTINEL_MODEL_ALIAS` | Modèle utilisé | `champion` (par défaut) |

L'image (`docker/api/Dockerfile`) est construite en deux étapes, n'installe que `requirements.txt` (les outils de
développement sont dans `requirements-dev.txt`), tourne avec un utilisateur sans privilèges et déclare un
`HEALTHCHECK` sur `/health`. Prometheus collecte `/metrics` de l'API (cible `opssentinel-api`).

> Ne jamais lancer `docker compose down -v` : cela supprimerait les données de Prometheus (15 jours de mesures).

### Monitoring du modèle (Grafana)

Tableau de bord **« OpsSentinel - Modèle »** (http://localhost:3001/d/opssentinel-modele, fichier
`docker/monitoring/grafana/dashboards/opssentinel-modele.json`, chargé automatiquement) : API en ligne, alarme, score actuel
et seuil, modèle en service (version, alias, algorithme), image en service (commit), âge de la dernière prédiction, score
et seuil dans le temps, alarme dans le temps, prédictions par statut (**ok**, **trou de mesure**, **erreur**), durée d'une
prédiction (médiane et 95e percentile) et requêtes HTTP par code.

L'API calcule seule une prédiction directe **toutes les 15 secondes** (`OPSSENTINEL_AUTOPREDICT_INTERVAL_S`, désactivé par
défaut, activé à 15 dans le compose) : sans cela, aucune métrique de score n'est produite. 15 s = trois lignes de 5 s, donc
chaque ligne est évaluée exactement une fois. Quand TeaStore et Locust sont arrêtés, toutes les prédictions sont des
« trous de mesure » et le score affiche « Pas de mesure » : c'est normal.

**Règles d'alerte** (`docker/monitoring/grafana/provisioning/alerting/opssentinel-modele.yml`, lues par Grafana au démarrage ;
après une modification : `docker restart grafana-opssentinel`, son volume de données est conservé) :

| Règle | Condition | Gravité |
|---|---|---|
| API indisponible | cible `opssentinel-api` hors ligne (ou disparue) pendant 1 min | critique |
| Alarme active | alarme du modèle active pendant 30 s | avertissement |
| Trop de trous de mesure | plus de 50 % des prédictions en trou de mesure sur 10 min, pendant 5 min | avertissement |

Aucune notification n'est configurée (ni mail, ni webhook) : l'état se lit dans *Grafana > Alerting > Alert rules*. La
troisième règle se déclenche tant que TeaStore et Locust sont arrêtés (aucune mesure Locust) : c'est attendu.

`python scripts/check_grafana_modele.py` vérifie que le tableau de bord et les règles sont chargés (mot de passe saisi de
façon masquée) ; avec `--test-alerte-api`, il arrête l'API environ 3 minutes pour voir la règle « API indisponible »
passer à *Firing*, puis redémarre le conteneur.

### Journal des alarmes

À chaque début et fin d'alarme, l'API écrit une ligne JSON dans ses logs (`docker logs opssentinel-api`) : type d'événement, heure UTC, score, seuil, modèle, sha de l'image et, pour la régression logistique, les 5 features qui contribuent le plus au score (coefficient × valeur normalisée ; `null` pour un modèle non linéaire). `GET /alarmes` renvoie les 50 derniers événements (journal en mémoire, perdu au redémarrage) ; le compteur `opssentinel_alarm_events_total` compte les débuts et les fins.

### Détection de dérive

Le service `drift` (profil Compose optionnel) compare toutes les 15 min les features des 60 dernières minutes à celles de l'entraînement
(Evidently) et expose la part de features en dérive : panneaux Grafana, alerte « Dérive détectée » à 30 % des features (19 sur 63) sur
2 calculs de suite, rapport HTML dans `reports/drift/`. La dérive **recommande** (nouvelle campagne étiquetée, `dataset_v4`, pipeline ML),
elle ne lance rien toute seule. Image séparée de l'API (Evidently n'est pas encore compatible avec pandas 3). Mise en service, choix du
seuil et limites : [docs/derive.md](docs/derive.md).

### Pipeline ML (champion contre challenger)

`python scripts/lancer_pipeline_ml.py` lance, après confirmation, le workflow `Pipeline ML` sur GitHub (depuis `main`,
jamais automatiquement) : validation des données (`scripts/validate_data.py`), entraînement d'un challenger avec contrôle
de reproductibilité, puis comparaison au champion sur val (PR-AUC +0,01, fausses alarmes, test de scénario, compatibilité
avec l'API). Il rend un verdict tracé dans MLflow ; si le verdict est « éligible », un job de **promotion** attend votre
approbation (environnement GitHub `production`) avant de déplacer l'alias `champion` (retour arrière : `scripts/rollback_model.py`).
Détails, secrets et environnement à créer, limites :
[docs/pipeline-ml.md](docs/pipeline-ml.md).

### Agent LLM de diagnostic (LLMOps)

À partir d'une alarme (format de `GET /alarmes`) et des mesures autour de son heure, l'agent rend un JSON : service suspect,
type de panne (`stop`, `pause`, `cpu`, `memory_leak`, `spike` ou `inconnu`), confiance, preuves citées et explication en 3 phrases.
Le LLM ne voit que des **faits numérotés calculés par du code** ; toute valeur qu'il cite est vérifiée, et une réponse qui invente
une valeur est remplacée par « inconnu ». Chaque appel est tracé (entrée, réponse, durée, tokens, coût estimé, version du prompt) dans
`reports/agent/traces.jsonl` et, avec `--mlflow`, dans MLflow. Le prompt est un fichier versionné (`src/agent/prompts/`).

```bash
python scripts/demo_agent.py --provider rules      # sans clé ni réseau (règles fixes)
python scripts/demo_agent.py                       # avec Claude si ANTHROPIC_API_KEY est dans .env (voir .env.agent.example)
python scripts/eval_agent.py --provider rules      # tableau d'évaluation sur les 24 incidents de val et test
python -m pytest tests/test_agent.py -q            # tests avec un faux LLM, sans réseau
```
Options du LLM, clé, traçage, résultats mesurés (le plancher « règles » ; aucun chiffre de vrai LLM tant qu'il n'a pas été lancé)
et limites : [docs/agent.md](docs/agent.md).

### Démonstration de la boucle complète

`python scripts/demo_boucle_complete.py` provoque 4 vraies pannes (fuite mémoire, arrêt, CPU, pic de trafic), mesure la détection
par l'API et l'alerte Grafana « Alarme active », et produit un rapport (environ 38 min). C'est une démonstration : elle ne sert
jamais à entraîner ni à régler un seuil. Contrôles seuls : `--check-only` ; plan seul : `--dry-run`. Détails, captures à prendre
et résultats : [docs/demo_boucle_complete.md](docs/demo_boucle_complete.md).

---

## 7. Workflow Git

- La branche **`main` est protégée** : aucun commit direct.
- **Une branche par ticket Jira**, nommée `feature/OPS-<numéro>-<description>`.
- Les **commits sont préfixés par la clé du ticket**.
- Chaque changement passe par une **Pull Request relue par un autre membre** de l'équipe.

```bash
git checkout -b feature/OPS-2-ingestion-smd
git commit -m "OPS-2: ajoute le chargement des fichiers SMD"
git push -u origin feature/OPS-2-ingestion-smd
# puis ouvrir une Pull Request vers main
```

**Intégration continue (GitHub Actions, `.github/workflows/ci.yml`)** : à chaque push et à chaque pull request,
deux jobs indépendants tournent, et l'échec de l'un d'eux bloque le CI.

| Job | Ce qu'il vérifie |
|---|---|
| *Tests rapides* | `pip install -r requirements-dev.txt` puis `pytest -m "not slow"` (aucune donnée ni modèle nécessaire) |
| *Image Docker de l'API* | L'image `docker/api/Dockerfile` se construit, démarre, répond sur `/live`, tourne en non-root (`scripts/smoke_test_api_image.py`) |

Après un CI réussi sur `main`, le **CD** (`.github/workflows/cd.yml`) publie l'image de l'API sur GHCR (voir 6 ter). Le CI n'utilise aucun secret. Les tests lents (rejeu complet de `dataset_v2`) ne tournent pas dans le CI : ils ont besoin
des données DVC et sont prévus dans le pipeline ML. Pour exécuter les mêmes vérifications en local :

```bash
python -m pytest -m "not slow"
docker build -f docker/api/Dockerfile -t opssentinel-api:ci .
python scripts/smoke_test_api_image.py opssentinel-api:ci
```

**Rendre le CI obligatoire avant la fusion** : *Settings → Rules → Rulesets → New branch ruleset* sur `main`, cocher
*Require a pull request before merging* et *Require status checks to pass* (choisir *Tests rapides* et *Image Docker de
l'API*, visibles après un premier run), puis *Block force pushes*. Laisser la liste « Bypass » vide pour que la règle
s'applique aussi au propriétaire du dépôt.

---

## 8. Feuille de route

Plan sur 8 semaines.

- [x] Initialisation du repository
- [ ] **S1-2 — Données et baseline** : ingestion, validation, premier détecteur de référence
- [ ] **S3-4 — API déployée, monitoring, boucle complète** : API de scoring, monitoring, cycle de bout en bout
- [ ] **S5-6 — Drift, réentraînement automatique, agent** : détection de drift, réentraînement automatique, agent de diagnostic
- [ ] **S7 — LLMOps complet et Power BI** : traçage et évaluation de l'agent (première version faite, OPS-23 : à mesurer avec un vrai LLM), dashboards Power BI
- [ ] **S8 — Documentation et démo** : documentation finale et démonstration

---

## 9. Références

- **SMD** (envisagé au départ, non utilisé par le modèle actuel) — Su, Y., Zhao, Y., Niu, C., Liu, R., Sun, W., Pei, D. *Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network* (OmniAnomaly). KDD 2019. [Dépôt](https://github.com/NetManAIOps/OmniAnomaly)
- **RCAEval** (envisagé au départ, non utilisé par le modèle actuel) — Pham, L. et al. *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems with Telemetry Data*. WWW 2025. [Dépôt](https://github.com/phamquiluan/RCAEval) · [Hugging Face](https://huggingface.co/datasets/phamquiluan/RCAEval)
