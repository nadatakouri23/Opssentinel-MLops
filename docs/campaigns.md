# Campagnes d'incidents

Script : [`scripts/run_campaign.py`](../scripts/run_campaign.py). Il enchaîne des incidents
(voir [incidents.md](incidents.md)) séparés par des périodes normales, sans surveillance, pour
constituer le jeu de données d'entraînement. Le plan est défini dans `configs/`.

| Fichier | Contenu |
|---|---|
| `configs/campaign_pilot.yaml` | Pilote d'environ 1 h : un incident de chaque type (5 incidents) |
| `configs/campaign_main.yaml` | Campagne principale : 4 types × 5 services + spike = 21 combinaisons × 3 répétitions = **63 incidents** |

Services visés : `webui`, `auth`, `persistence`, `image`, `recommender`. Pas `db` ni `registry`
(les séquelles d'un arrêt n'ont jamais été vues sur une campagne).

## Commandes

```powershell
python scripts/run_campaign.py configs/campaign_pilot.yaml --dry-run   # plan + durée estimée, rien n'est exécuté
python scripts/run_campaign.py configs/campaign_pilot.yaml             # lance la campagne
python scripts/run_campaign.py --resume <campaign_id>                  # reprend après une interruption
```

Prérequis : Docker Desktop, TeaStore, la pile de monitoring, et Locust **avec un test en cours**
(interface sur le port 8090). L'ordinateur ne doit pas se mettre en veille : la veille fait
dériver l'horloge de la VM Docker et les incidents suivants seraient refusés.

## Déroulement

1. **Pré-contrôles** : horloge alignée avec Prometheus, Locust en cours, application saine,
   format du fichier d'étiquettes compatible. Sinon : arrêt avant toute action.
2. **Chauffe** (`warmup_minutes`, 10 min) sans incident, à `start_users` utilisateurs. Elle est
   enregistrée comme **période à exclure** (`excluded_periods` du journal).
3. Pour chaque incident : **période normale** de durée aléatoire (`normal_minutes`, 4 à 8 min),
   puis l'incident, exécuté par `inject_incident.py`.
4. **Période normale finale**, puis fin.

### Reproductibilité

Le plan est tiré avec `seed` : même graine et même fichier donnent le même ordre des incidents
et les mêmes durées de périodes normales (vérifié : deux `--dry-run` du plan principal sont
identiques). La graine est enregistrée dans le journal. Les variations de charge utilisent
une graine dérivée (`<seed>:<n° d'incident>`), donc elles sont aussi rejouables par incident,
mais le trafic réel de Locust, lui, reste aléatoire.

### Variation de la charge pendant les périodes normales

Toutes les `change_every_seconds` (60 s), le nombre d'utilisateurs Locust bouge d'au plus
`max_step` (3) en restant entre `users_min` (5) et `users_max` (20). Chaque changement est écrit
avec son heure UTC dans `load_changes.csv` : cela permet de distinguer ces variations
**normales** des incidents. Les pics de trafic des incidents `spike` ne sont pas dans ce fichier
mais dans les étiquettes.

### Arrêts de sécurité

La campagne s'arrête (code de sortie 2), lance un `reset` et note la raison dans le journal si :
- un incident se termine avec un `status` autre que `ok` (`NOT_RECOVERED`, `RESTORE_FAILED`, …) ;
- `inject_incident.py` refuse de partir sans produire d'étiquette (contrôle d'horloge, application
  non saine, etc.) ;
- Locust ne répond plus ou n'atteint pas le nombre d'utilisateurs demandé.

`Ctrl+C` interrompt proprement : si un incident était en cours, il est levé (`reset`) et marqué
`interrupted`.

### Reprise

`--resume <campaign_id>` relit le journal, fait un `reset` si un incident était en cours, saute
les incidents déjà `done` et refait les incidents `interrupted`. Les incidents en `failed` ne sont
**pas** refaits, sauf avec `--retry-failed`. Une période normale précède de nouveau chaque
incident restant. La chauffe n'est pas refaite si elle était terminée.

## Fichiers produits (dans `data/raw/`, ignoré par Git)

| Fichier | Contenu |
|---|---|
| `campaigns/<campaign_id>/journal.json` | Journal de la campagne (voir ci-dessous) |
| `campaigns/<campaign_id>/load_changes.csv` | Changements du nombre d'utilisateurs Locust décidés par la campagne |
| `incident_labels_v4.csv` | Étiquettes de tous les incidents ; `campaign_id` relie chaque ligne à sa campagne |

`campaign_id` = `<nom>-<AAAAMMJJ>T<HHMMSS>Z` (heure UTC de lancement).

### `journal.json`

| Champ | Signification |
|---|---|
| `campaign_id`, `name`, `seed`, `config_file`, `config` | Identité et copie de la configuration utilisée |
| `started_utc/epoch`, `ended_utc/epoch` | Début et fin (UTC et epoch) |
| `status` | `running`, `completed`, `aborted`, `interrupted` |
| `abort_reason` | Raison de l'arrêt de sécurité |
| `warmup_done`, `excluded_periods` | Chauffe terminée ; périodes à exclure (`reason`, début et fin UTC/epoch) |
| `plan` | Plan prévu : par incident `index`, `type`, `service`, `value`, `duration`, `normal_before_seconds`, `state` (`pending`, `running`, `done`, `failed`, `interrupted`), `attempts`, `incident_id`, `label_status` |
| `tail_normal_seconds` | Durée de la période normale finale |
| `executed` | Incidents réellement exécutés (identifiant, heures epoch, `recovery_seconds`, `status`) |
| `resumed` | Heures UTC des reprises |
| `labels_file`, `load_changes_file` | Chemins des fichiers associés |

### `load_changes.csv`

| Colonne | Signification |
|---|---|
| `campaign_id` | Campagne |
| `phase` | `warmup` ou `normal` |
| `utc`, `epoch` | Moment du changement |
| `users_from`, `users_to` | Nombre d'utilisateurs avant et après |
| `spawn_rate` | Utilisateurs créés par seconde pour ce changement |
| `reason` | `start` (état de départ) ou `variation` |

## Format du fichier de configuration

| Clé | Rôle |
|---|---|
| `campaign` | Nom (préfixe de `campaign_id`) |
| `seed` | Graine du tirage |
| `warmup_minutes` | Chauffe sans incident |
| `normal_minutes.min/max` | Bornes de la période normale avant chaque incident (minutes, décimales permises) |
| `recovery_allowance_seconds` | Estimation du rétablissement par incident, **pour le dry-run uniquement** |
| `repetitions`, `shuffle` | Répétitions de la liste, ordre mélangé ou non |
| `locust` | `url`, `start_users`, `users_min`, `users_max`, `change_every_seconds`, `max_step`, `spawn_rate` |
| `labels_file`, `output_dir` | Fichier d'étiquettes et dossier des campagnes |
| `incidents` | Liste `{type, service, duration, value}` (`service` inutile pour `spike`) |
| `inject_extra_args` | (facultatif) arguments ajoutés à `inject_incident.py` |

## Durées

Le `--dry-run` calcule la durée du plan tiré, avec des bornes. Il ajoute 20 s par incident pour
le rétablissement : c'est une **estimation** (environ 10 s mesurés sur `recommender` et `db`),
non mesurée sur une campagne complète.

| Plan | Incidents | Durée du plan tiré | Bornes |
|---|---|---|---|
| pilote | 5 | 54 min | 44 min à 1 h 07 |
| principal | 63 | 8 h 32 | 6 h 23 à 10 h 39 |

Le plan principal dépasse donc 8 h avec des périodes normales de 4 à 8 min. Pour le raccourcir,
réduire `normal_minutes` ou le nombre de répétitions dans `configs/campaign_main.yaml`.

## À savoir

- Après chaque incident, la latence peut mettre plus longtemps que `recovery_seconds` à revenir
  à la normale (voir `incidents.md`) : prévoir une marge lors de la construction du dataset.
- La période de chauffe est à exclure de l'entraînement.
- Prometheus ne garde les données que 15 jours : exporter avant.
- Le trafic de la chauffe et des périodes normales n'est pas constant (variation 5 à 20 utilisateurs).
