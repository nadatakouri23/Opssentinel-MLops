# Scénarios d'incidents

Script : [`scripts/inject_incident.py`](../scripts/inject_incident.py). Il provoque une panne
contrôlée sur un service TeaStore, la lève, mesure le rétablissement et écrit une
**étiquette** : l'heure exacte de l'incident, utile pour entraîner et évaluer le détecteur
d'anomalies à partir des données de Prometheus.

Prérequis : Docker Desktop, TeaStore, la pile de monitoring et Locust démarrés (voir la
section « Monitoring » du README).

## Principe d'une exécution

1. **Contrôles préalables** (sinon arrêt, sans étiquette) : horloges alignées (voir plus bas)
   et application saine.
2. **Injection** de la panne, puis attente de `--duration` secondes.
3. **Levée** de la panne (`restore`). `Ctrl+C` lève aussi la panne proprement.
4. **Mesure du rétablissement** : voir ci-dessous.
5. **Étiquette** ajoutée dans `data/raw/incident_labels_v4.csv` (dossier ignoré par Git).

Toutes les heures sont en **UTC**, avec leur équivalent en secondes epoch, pour s'aligner
sur Prometheus (`start_epoch` s'utilise directement dans une requête ou un export).

### Contrôle d'horloge (Windows / Prometheus)

Les étiquettes sont horodatées avec l'horloge de **Windows**, alors que Prometheus horodate
avec celle de la **VM Docker (WSL2)**, qui peut dériver après une mise en veille. Avant chaque
incident, le script interroge `time()` sur Prometheus et calcule
`écart = heure locale UTC − heure Prometheus` (l'heure locale est prise au milieu de
l'aller-retour HTTP). Si l'écart dépasse **2 secondes**, l'incident est **refusé**. Corrige en
redémarrant Docker Desktop, ou avec `wsl --shutdown` puis en relançant Docker Desktop et la
pile de monitoring. L'écart mesuré est enregistré dans `clock_offset_s`.

`python scripts/inject_incident.py check-clock` affiche seulement cet écart (code de sortie 1
s'il dépasse le seuil). Si Prometheus est injoignable, l'incident est refusé : l'horloge ne
peut pas être vérifiée.

### Rétablissement fonctionnel et rétablissement de la latence

Le script mesure le **rétablissement fonctionnel** : l'application est déclarée rétablie quand
**les deux** conditions sont vraies :

- la page `…/tools.descartes.teastore.webui/status` affiche les 5 services (WebUI, Auth,
  Persistence, Recommender, Image) en `OK` (`OK and populated` / `OK and trained` pour les
  trois derniers) ;
- **5 requêtes consécutives** à la boutique (accueil, catégorie, produit, connexion)
  répondent en HTTP 200.

Les deux sont nécessaires. Mesuré sur `recommender` arrêté : la boutique répondait en 200
alors que la page Status indiquait `Offline`, et échouait pendant la transition `Training`.
Délai maximal : `--recovery-timeout` (défaut 420 s) ; au-delà, `status = NOT_RECOVERED`.

Ce n'est **pas** le rétablissement de la **latence** : une application peut répondre « OK »
alors que ses temps de réponse sont encore dégradés (files d'attente à vider, caches froids,
service qui rattrape son retard). Pour `cpu` et `spike`, la page Status ne signale souvent
rien (mesuré pour `cpu` sur `recommender` : `recovery_seconds` proche de 0), et le retour à la
latence normale est **plus long** que `recovery_seconds` ; il ne se lit que dans les
métriques (Prometheus, Locust). **Lors de la construction du dataset, il faudra ajouter une
marge après chaque incident** (au-delà de `restore_epoch` et `recovered_epoch`) avant de
considérer les données comme « normales », et ne pas les utiliser comme exemples normaux
pendant cette marge. La durée de cette marge reste à déterminer en regardant les courbes ;
elle n'est pas encore mesurée.

### Séquelles (services dépendants bloqués)

Si, `--grace` secondes (défaut **180**) après la levée de la panne, un service **autre que
celui injecté** est toujours **hors ligne ou en erreur** d'après la page Status (cellule ni
`success` ni `warning`, ou ligne absente), il est redémarré **une seule fois**
(`docker restart`) et noté dans `side_effects` (`restart:persistence`). Un service **en cours
de préparation** (`warning`, par exemple `Training` pour `recommender`) n'est **jamais**
redémarré. Le service injecté non plus. Seul `Training` a été observé comme état de
préparation ; les autres ne sont pas vérifiés.

## Les types de panne

| Type | Ce que ça imite | Comment | Paramètres |
|---|---|---|---|
| `stop` | Crash ou arrêt d'un service | `docker stop` puis `docker start` | `--service` |
| `pause` | Processus gelé, machine saturée ou en pause (ne répond plus mais garde son état) | `docker pause` puis `docker unpause` | `--service` |
| `cpu` | Service à court de CPU (voisin bruyant, quota trop bas) | quota CPU (`docker update --cpu-quota`), retiré avec `--cpu-quota -1` | `--service`, `--value` coeurs (défaut 0.25) |
| `memory` | Service à court de mémoire | limite mémoire (`docker update --memory`) | `--service`, `--value` (ex. `300m`) ; sans `--value` : ~120 % de la mémoire utilisée |
| `spike` | Pic de trafic | change le nombre d'utilisateurs de Locust via son interface web, puis le remet | `--value` utilisateurs (défaut 100), `--spawn-rate` (défaut 10), `--locust-url` |

Options communes : `--duration` (défaut 120 s), `--labels`, `--recovery-timeout` (défaut 420 s),
`--grace` (défaut 180 s), `--prometheus-url`, `--force` (ne pas exiger une application saine
avant), `--dry-run`.

### Effets attendus et risques

| Type | Effet attendu | Risques |
|---|---|---|
| `stop` | Pages ou fonctions du service indisponibles ; la page Status le passe `Training` puis `Offline` (observé sur `recommender`) ; erreurs côté Locust | Arrêter `db` ou `registry` peut laisser des services dépendants bloqués : voir « Séquelles » |
| `pause` | Idem `stop` côté visible (`Offline` après environ 12 s observés sur `recommender`) ; reprise quasi immédiate à la levée | Les connexions en attente peuvent expirer |
| `cpu` | Latence en hausse sur le service et ses appelants | Observé sur `recommender` à 0,1 coeur pendant 25 s : **la page Status ne signale rien**. L'effet se lit dans les métriques de latence, pas dans Status |
| `memory` | Ralentissements ; si la limite est sous la mémoire utilisée, le service est tué (`oom_killed`) | Limite < mémoire utilisée **refusée** sans `--allow-kill`. Un service tué est relancé par le script (`side_effects = start_needed_after_kill`) |
| `spike` | CPU, mémoire et latence en hausse sur tous les services | Sur 16 Go de RAM, 100 utilisateurs peuvent saturer la machine ; commencer avec peu |

### Signatures observées pendant le pilote (campagne `pilot-20261203T003206Z`)

Mesurées dans Prometheus, une fois par type, sur un seul incident chacun : ce sont des
observations, pas des statistiques.

| Incident | Ce qui a bougé | Ce qui n'a presque pas bougé |
|---|---|---|
| `cpu` webui (0,25 cœur) | CPU de `webui` plafonné à 0,253 cœur (contre 2,475 hors incident) ; **débit Locust effondré** (603 requêtes en 2 min) | Erreurs : 0 |
| `spike` (50 utilisateurs) | Débit Locust : 326 req/s en moyenne, contre 270 hors incident | Erreurs : 0 |
| `memory` auth (limite ~120 %) | Limite mémoire visible de 01:01:14 à 01:03:09 | Débit et erreurs normaux : la limite n'a rien dérangé de visible |
| `stop` recommender | CPU : trou de données ; **mémoire figée** à sa dernière valeur (515 125 248 octets) ; 67 erreurs (environ 0,4 %) | Pas de trou dans la mémoire : cAdvisor ré-expose la dernière valeur |
| `pause` image | CPU à 0,0000 (contre 0,63 hors incident) ; 4 erreurs | |

À retenir : le **taux d'erreurs seul rate la plupart de ces incidents** (TeaStore répond souvent
200 même quand un service est tombé). Le débit, le CPU par service et la mémoire sont de
meilleurs signaux. Le tableau de bord a un panneau « Erreurs par seconde » en plus du pourcentage.

Limites connues :
- `docker update --cpus 0` et `--memory 0` **ne retirent pas** une limite (testé). Le script
  retire le quota CPU avec `--cpu-quota -1` et remonte la limite mémoire à la mémoire totale
  de la VM Docker, ce qui équivaut à aucune limite.
- Pour `spike`, le *spawn rate* d'origine de Locust n'est pas lisible par son API : le script
  utilise `--spawn-rate` pour monter et redescendre.
- `reset` remet le nombre d'utilisateurs d'origine de Locust si un pic a été interrompu
  brutalement (l'état est mémorisé dans `data/raw/.incident_state.json`).

## `reset`

`python scripts/inject_incident.py reset` : relance les services arrêtés, fait `unpause`,
retire les limites CPU et mémoire, et remet Locust à son nombre d'utilisateurs d'origine si
connu. À utiliser en cas de doute après une interruption brutale.

## Format du fichier d'étiquettes

`data/raw/incident_labels_v4.csv`, une ligne par incident. Le script refuse d'écrire dans
un fichier dont l'en-tête est différent.

| Colonne | Signification |
|---|---|
| `incident_id` | Identifiant court unique de l'incident |
| `campaign_id` | Identifiant de la campagne qui a lancé l'incident (voir [campaigns.md](campaigns.md)) ; vide pour un incident lancé à la main |
| `type` | `stop`, `pause`, `cpu`, `memory` ou `spike` |
| `service` | Service TeaStore touché (vide pour `spike`) |
| `parameter` | Valeur utilisée : coeurs (`cpu`), limite **en octets** (`memory`), utilisateurs (`spike`) ; vide pour `stop` et `pause` |
| `start_utc` / `start_epoch` | Juste avant l'injection de la panne |
| `restore_utc` / `restore_epoch` | Juste après la levée de la panne |
| `recovered_utc` / `recovered_epoch` | Moment où l'application est rétablie (voir la méthode ci-dessus) ; vide si non rétablie |
| `recovery_seconds` | `recovered_epoch − restore_epoch`, en secondes ; vide si non rétablie |
| `status` | `ok`, `NOT_RECOVERED` (délai dépassé), `interrupted` (Ctrl+C), `INJECT_FAILED`, `RESTORE_FAILED` (lancer `reset`) |
| `oom_killed` | `True` si Docker a tué le conteneur par manque de mémoire (vide pour `spike`) |
| `restarted` | `True` si le conteneur a redémarré tout seul pendant l'incident |
| `side_effects` | Actions de rattrapage, séparées par `;` : `restart:<service>` (dépendant redémarré), `start_needed_after_kill` (conteneur relancé après un OOM), `unpause_needed`, `restart_failed:<service>` |
| `clock_offset_s` | Écart d'horloge mesuré avant l'incident : heure locale UTC − heure Prometheus, en secondes (signe + : Windows en avance). Doit rester dans ±2 s |

Fenêtre d'incident pour l'entraînement : de `start_epoch` à `restore_epoch`. La période de
récupération va de `restore_epoch` à `recovered_epoch`.

## Bonnes pratiques

- Laisser **environ 5 minutes** de fonctionnement normal entre deux incidents.
- Ne pas réutiliser les périodes où Locust pointait vers une mauvaise adresse (erreurs à 100 %).
- Ajouter une marge après chaque incident (voir « Rétablissement fonctionnel et rétablissement de la latence »).
- Lancer `check-clock` après une mise en veille de la machine.
- Tester d'abord sur `recommender` (service le moins critique), avec une courte durée.
