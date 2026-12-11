# Démonstration de la boucle complète

Cette démonstration prouve en direct toute la chaîne d'OpsSentinel :

```
vraie panne (inject_incident.py) -> TeaStore -> cAdvisor / Locust -> Prometheus
        -> API (prédicteur automatique, toutes les 15 s) -> alarme
        -> tableau de bord Grafana « OpsSentinel - Modèle » -> alerte « Alarme active » en firing
```

Script : [`scripts/demo_boucle_complete.py`](../scripts/demo_boucle_complete.py).

> **C'est une démonstration, pas une évaluation.** Elle ne sert jamais à entraîner, à régler un seuil
> ou à choisir un modèle. Les mesures de référence du modèle restent celles de
> [`examen_final.json`](examen_final.json) (campagne mixte, jeu de test).

## Ce que fait le script

1. **Contrôles préalables.** Il refuse de démarrer, sans rien toucher, si l'un des points bloquants
   échoue : TeaStore sain, Locust en cours (5 à 20 utilisateurs), API `healthy` avec prédicteur
   actif et vrais scores, cible Prometheus `opssentinel-api` UP, horloge alignée, mémoire libre
   suffisante (VM Docker et ordinateur), règle Grafana « Alarme active » chargée, aucun incident
   resté en cours. Deux points sont seulement signalés : l'image de l'API issue du CD
   (`image_sha` ≠ `dev`) et la mémoire nécessaire à la fuite.
2. **Confirmation.** Il affiche le plan et attend que tu tapes `OUI`. Sans terminal interactif, il refuse.
3. **Scénario** (une période normale avant chaque panne) :

   | Étape | Durée | Détail |
   |---|---|---|
   | Chauffe | 5 min | pas de panne, période exclue |
   | Normale | 4 min | |
   | 1. `memory_leak` sur `recommender` | 180 s | +50 Mo / 15 s, plafond 600 Mo |
   | Normale | 4 min | |
   | 2. `stop` sur `recommender` | 90 s | |
   | Normale | 4 min | |
   | 3. `cpu` sur `webui` | 120 s | limite à 0,25 cœur |
   | Normale | 4 min | |
   | 4. `spike` | 120 s | 50 utilisateurs Locust |
   | Normale finale | 3 min | |

   La fuite est en premier : c'est là que la mémoire libre est maximale. Si elle est quand même
   refusée faute de mémoire, elle est **sautée**, notée dans le rapport, et la démonstration continue.
   Le `stop` dure 90 s (et non 60 s) car la règle Grafana attend 30 s et n'est évaluée que toutes
   les 30 s : avec 60 s, elle pourrait ne pas avoir le temps de s'allumer.
4. **Surveillance continue** : toutes les 5 s l'alarme et le score de l'API, toutes les 10 s l'état
   des règles Grafana. Tout est écrit dans `chronologie.csv`.
5. **Remise à la normale**, quoi qu'il arrive (erreur, Ctrl+C) : `inject_incident.py reset`.
6. **Rapport** : tableau des pannes et fausses alarmes.

Durée prévue : **environ 38 min** (réelle : 33 min) (maximum possible : un rétablissement lent peut ajouter jusqu'à 7 min).
Mémoire : au moins 2 100 Mo disponibles dans la VM Docker pour la fuite (plafond de 600 Mo + 1 500 Mo
de marge), 1 500 Mo pour le reste de la démonstration.

## Commandes

```powershell
python scripts/demo_boucle_complete.py --dry-run      # plan et durée, ne touche à rien
python scripts/demo_boucle_complete.py --check-only   # contrôles préalables seulement, aucun incident
python scripts/demo_boucle_complete.py                # démonstration complète (confirmation « OUI »)
```

Le mot de passe Grafana est saisi au lancement (saisie masquée) ; il n'est ni affiché ni écrit.
Ne pas mettre l'ordinateur en veille : cela fait dériver l'horloge de la VM Docker.

## Définitions

| Terme | Définition |
|---|---|
| Première alarme | Première prédiction de l'API où les 3 dernières lignes consécutives dépassent le seuil (`opssentinel_alarm` passe à 1), entre le début de la panne et 60 s après sa levée. L'heure retenue est celle de la prédiction. |
| Délai de détection | Première alarme − début de la panne. Précision : 15 s (intervalle du prédicteur). |
| Détectée | Une première alarme existe dans la fenêtre ci-dessus. Une alarme déjà active avant la panne ne compte pas. |
| Alerte Grafana | Pire état de la règle « Alarme active » (normal, en attente, déclenchée) entre le début de la panne et 120 s après son rétablissement ; délai avant « déclenchée » mesuré depuis le début de la panne. |
| Fausse alarme | Série d'alarme présente pendant une période normale. La chauffe et les 90 s qui suivent chaque rétablissement sont exclues (la latence met plus de temps à revenir que le rétablissement fonctionnel, voir [incidents.md](incidents.md)). |

## Fichiers produits

Dans `data/demo/<campaign_id>/` (ignoré par Git ; `campaign_id` = `demo-AAAAMMJJTHHMMSSZ`) :

| Fichier | Contenu |
|---|---|
| `incident_labels.csv` | Étiquettes des pannes, dans un fichier **séparé** de `data/raw/incident_labels_v4.csv` |
| `chronologie.csv` | Relevés toutes les 5 s : alarme, score, seuil, états des 3 règles Grafana |
| `resultats.json` | Phases, mesures par panne, fausses alarmes |
| `rapport.md` | Rapport lisible (tableau des pannes) |
| `periode_demo.json` | Fenêtre de la démonstration, marquée **à exclure de tout entraînement** |

### Garde-fous

- Les fichiers sont sous `data/demo/`, jamais sous `data/raw/` : `build_dataset.py` n'y lit que
  `data/raw/campaigns/*/journal.json`, les exports Prometheus et `incident_labels_v4.csv`.
- **Attention aux exports Prometheus** : si tu exportes plus tard une fenêtre qui contient la
  démonstration, retire-la en t'appuyant sur `periode_demo.json`. Les pannes de la démonstration
  ne doivent jamais entrer dans un jeu d'entraînement.
- Des tests (`tests/test_demo_boucle_complete.py`) vérifient que le script n'ouvre aucun jeu de
  données ni `test_externe`, qu'il écrit hors de `data/raw/`, qu'il remet tout en état après une erreur
  ou Ctrl+C, et que seul le refus de mémoire de la fuite est toléré (toute autre panne qui échoue arrête la démonstration).

## Captures Grafana à prendre

Tableau de bord « OpsSentinel - Modèle » (http://localhost:3001), plage « 30 dernières minutes »,
puis « 45 dernières minutes » pour la dernière. Garde l'heure visible dans la capture.

| # | Moment | Ce qu'il faut voir | Pourquoi |
|---|---|---|---|
| 1 | Pendant la **chauffe**, avant la première panne | Alarme éteinte, score sous le seuil, « Image en service » avec le commit, prédictions « ok » | État normal de référence |
| 2 | **Quelques secondes après le début de la fuite mémoire** (le terminal affiche l'incident), dès que « Alarme » passe à 1 | Score au-dessus du seuil, tuile « Alarme » active | Détection par l'API |
| 3 | **Environ 1 minute après la première alarme** (page Alerting > Alert rules) | Règle « Alarme active » à l'état Firing | L'alerte Grafana se déclenche |
| 4 | **Fin de la fuite mémoire**, avant la levée (le terminal affiche « encore ... s » proche de 0) | Bande d'alarme sur toute la durée de la panne | Panne longue détectée sur sa durée |
| 5 | **Pendant le `stop`**, et 2 minutes après | Score qui monte puis redescend, « Prédictions par statut » | Effet d'un arrêt franc |
| 6 | **À la fin** de la démonstration | Vue d'ensemble de 40 min : 4 bandes d'alarme, prédictions par statut, latence de l'API | Résumé de toute la chaîne |

## Résultats

Exécution du 10 décembre 2026 (`demo-20261210T223837Z`, 22:40 à 23:13 UTC, soit 33 min), image de l'API
`622bf11` (commit de fusion de la partie 3, publiée par le CD). Les 4 pannes ont été rétablies
(`status = ok`), aucune n'a été sautée : la VM Docker avait 3,4 Go de mémoire disponible pour la fuite.

| Panne | Service | Détectée | Délai de détection | Alerte Grafana | Délai avant firing |
|---|---|---|---|---|---|
| memory_leak | recommender | oui | 40 s | déclenchée | 91 s |
| stop | recommender | oui | 34 s | déclenchée | 78 s |
| cpu | webui | oui | 32 s | déclenchée | 94 s |
| spike | — | oui (limite) | 29 s | **non déclenchée** | — |

Fausses alarmes : **0** sur 13 min 06 s de période normale comptée.

Ce que montrent ces chiffres :

- **La chaîne complète fonctionne** : les 4 pannes ont allumé l'alarme de l'API entre 29 et 40 s après
  leur début, et l'alerte Grafana « Alarme active » est passée en *Firing* pour 3 pannes sur 4.
- **Le `spike` est à la limite.** L'alarme n'a duré qu'une seule prédiction (15 s, à 23:08:46), avec un score
  de −0,18 pour un seuil de −0,36, donc juste au-dessus. La règle Grafana exige 30 s d'alarme continue :
  elle n'a même pas atteint l'état « en attente ». C'est cohérent avec l'examen final, où le spike est le
  type le plus court à détecter mais aussi le moins marqué. Ce n'est pas corrigé ici : la démonstration
  ne sert pas à régler une règle ni un seuil.
- **Le délai avant *Firing* (78 à 94 s)** dépasse de peu la durée du `stop` (90 s) : c'est la raison du
  choix de 90 s plutôt que 60 s pour cette panne.
- **Deux alarmes courtes ont eu lieu pendant la chauffe** (22:40:13 et 22:41:44, 15 s chacune). La chauffe
  est exclue du comptage par construction, et la règle Grafana ne s'est pas déclenchée. Elles sont signalées
  par honnêteté : elles surviennent dans les premières minutes qui suivent le démarrage de la charge.

## Limites

- Échantillon minuscule (4 pannes, environ 13 min de période normale comptée) : on montre que la
  chaîne fonctionne, on ne mesure ni un rappel ni un taux de fausses alarmes. Pour cela, voir
  [`examen_final.json`](examen_final.json).
- Délais précis à 15 s près.
- La règle d'alerte attend 30 s et est évaluée toutes les 30 s : une panne très courte peut finir
  avant que l'alerte s'allume. Ce n'est pas un défaut de détection de l'API, mais une propriété de la
  règle ; elle n'est pas modifiée dans cette partie.
- Une seule exécution, avec un trafic Locust fixe : pas de variation de charge.
