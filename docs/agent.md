# Agent LLM de diagnostic (OPS-23, première version)

## À quoi ça sert
Quand l'alarme se déclenche, l'agent répond à : **quel service est en cause, quel type de panne, avec quelle confiance, et sur quelles mesures ?**
Il reçoit l'événement d'alarme (format de `GET /alarmes`) et les mesures autour de cette heure, et rend un JSON :

```json
{"service": "webui", "type": "stop", "confiance": "haute",
 "preuves": [{"id": "mesure.cpu_webui.maintenant", "valeur": null}, {"id": "mesure.cpu_webui.il_y_a_60s", "valeur": 1.998}],
 "explication": "Trois phrases en français."}
```
Types possibles : `stop`, `pause`, `cpu`, `memory_leak`, `spike`, ou `inconnu`.

## Comment il évite d'inventer (règle stricte)
1. Du **code** (pas le LLM) transforme l'alarme et les mesures en **faits numérotés** : `mesure.cpu_webui.il_y_a_60s = 1.998`. Une mesure qui a disparu est un fait (`null`).
2. Le LLM ne voit que ces faits (`src/agent/facts.py`).
3. Sa réponse est **vérifiée** (`src/agent/validate.py`) : JSON valide, mots autorisés seulement, chaque preuve a un identifiant qui existe et **exactement** la valeur du fait, aucun nombre dans l'explication qui ne soit la valeur d'un fait, un type de panne annoncé exige au moins une preuve.
4. Si la vérification échoue (valeur inventée, JSON cassé, LLM en panne), l'agent répond **« inconnu »** avec la raison, jamais la réponse douteuse.

## Le LLM : 3 options
| | A. API Claude (recommandé pour la démo) | B. Modèle local (Ollama) | C. Règles sans LLM |
|---|---|---|---|
| Principe | `claude-haiku-5-5` via l'API Anthropic | petit modèle sur ta machine (ex. `qwen2.5:3b`) | règles fixes sur les mêmes faits |
| Avantages | meilleur raisonnement, rapide, aucun besoin de RAM ici | gratuit, hors ligne, rien ne sort de la machine | gratuit, instantané, hors ligne, déterministe |
| Inconvénients | clé + Internet + coût (≈ 0,0003 $ par diagnostic, **estimation**) ; les faits (nombres, noms de services) partent chez Anthropic, rien de secret | **TeaStore occupe presque toute la RAM** : il faut ≈ 2–3 Go libres, sinon la machine swappe et tout ralentit ; qualité plus faible | ne généralise pas ; faible sur `cpu` et `pause` (voir plus bas) |
| Lancer | `--provider anthropic` | `--provider ollama --model qwen2.5:3b` | `--provider rules` |

**Variante A' : Gemini (Google)**, `--provider gemini` (modèle par défaut `gemini-2.5-flash`, clé `GEMINI_API_KEY` créée dans Google AI Studio). Mêmes avantages et mêmes inconvénients que A (clé, Internet, les faits partent chez Google). Écrit d'après la documentation de l'API REST, **testé seulement avec des réponses simulées, jamais avec un vrai appel** ; le prix du modèle dans le code est une estimation à vérifier.

Recommandation : **A pour la démo**, **C comme secours hors ligne** et comme plancher de comparaison. B seulement si tu libères de la mémoire.

### Mettre la clé (toi seul, jamais dans le chat ni le code)
```
pip install -r requirements-agent.txt
copy .env.agent.example .env      # puis ouvre .env et colle ta clé après ANTHROPIC_API_KEY= (ou GEMINI_API_KEY=)
```
`.env` est ignoré par Git (vérifié : `git check-ignore .env`). Le code ne lit la clé que dans l'environnement et ne l'écrit dans aucune trace.

## LLMOps : le traçage
Chaque appel est tracé : **entrée** (prompt + faits), **réponse brute**, **diagnostic**, **durée**, **tokens**, **coût estimé**, **version et empreinte du prompt**, modèle, validité de la réponse, nombre de valeurs inventées.
- Toujours : `reports/agent/traces.jsonl` (une ligne JSON par appel ; `reports/` est ignoré par Git).
- En plus avec `--mlflow` : une trace MLflow (span) envoyée à `MLFLOW_TRACKING_URI` (DagsHub, dans `.env`). Testé ici sur une base MLflow locale (la trace est bien relue avec ses attributs). **Non vérifié sur DagsHub** : si DagsHub refuse les traces, le programme continue avec le fichier local ; la solution de repli serait Langfuse.
- Le traçage ne fait jamais échouer un diagnostic.
- Le coût est une **estimation** (tarif public × tokens) ; la facture Anthropic fait foi.

Le prompt est un fichier versionné : `src/agent/prompts/diagnostic_v1.md`. Pour changer le prompt : créer `diagnostic_v2.md` (en-tête `version: v2`), jamais modifier v1 ; les traces gardent la version et l'empreinte.

## LLMOps : l'évaluation
`python scripts/eval_agent.py --provider rules` (ou `anthropic`, ou `ollama`)

- **Jeu** : les 24 incidents étiquetés de **val et test** de `dataset_v2` (jamais `test_externe`, jamais une session `demo-`).
- Pour chacun, on reconstitue l'événement d'alarme : on rejoue la régression logistique du pipeline (mêmes données, mêmes règles ; elle retrouve le champion) et on prend le premier instant où l'alarme se déclenche. Les 5 contributions viennent de `LoadedModel.expliquer`. Les 24 incidents déclenchent une alarme.
- **Mesures** : celles du dataset autour de cet instant (ce que Prometheus aurait donné ; Prometheus ne garde que 15 jours).
- Tableau : exactitude du service, du type, part d'« inconnu », taux de réponses avec valeurs inventées, taux de réponses rejetées ; détail dans `reports/agent/eval_<fournisseur>.json`.
- Un spike n'a pas de service précis : la bonne réponse de service est « inconnu ».

### Résultats déjà mesurés (fournisseur « règles », sans LLM)
| groupe | n | service | type | inconnu | inventées |
|---|---|---|---|---|---|
| tous | 24 | 37,5 % | 50,0 % | 45,8 % | 0 % |
| stop | 6 | 100 % | 100 % | 0 % | 0 % |
| spike | 2 | 100 % | 100 % | 0 % | 0 % |
| pause | 6 | 16,7 % | 66,7 % | 33,3 % | 0 % |
| cpu | 6 | 0 % | 0 % | 83,3 % | 0 % |
| memory_leak | 4 | 0 % | 0 % | 100 % | 0 % |

C'est le **plancher** à battre. **Aucun chiffre n'existe encore pour un vrai LLM** : aucune clé n'a été utilisée pour écrire cette version. Lance `python scripts/eval_agent.py --provider anthropic --limit 6` (quelques centimes au plus) puis sans `--limit`, et recopie le tableau ici.

## Démo (2 minutes)
```
python scripts/demo_agent.py --list                      # incidents disponibles
python scripts/demo_agent.py                             # incident connu : arrêt de webui
python scripts/demo_agent.py --incident <id> --provider anthropic --mlflow
python scripts/demo_agent.py --live                      # dernière alarme de GET /alarmes + mesures Prometheus (lecture seule)
```
Sans clé, la démo utilise les règles et le dit. La première exécution construit le jeu d'évaluation (≈ 1–2 min) puis le met en cache (`reports/agent/evalset_cache.json`) ; ensuite c'est rapide. Le mode `--live` n'a **pas** été exécuté en vrai (aucun conteneur n'a été lancé pour cette version) : il réutilise `fetch_raw_window` (lecture seule).

## Limites connues
- **memory_leak** : le dataset n'a pas de signal visible pour ce type (il a été exclu de la détection) ; la réponse honnête de l'agent est « inconnu ».
- 24 incidents, c'est peu : un écart de 1 incident = 4 points. Ne pas sur-interpréter.
- Si on règle le prompt en regardant ce tableau, val et test deviennent des données de réglage : pour une vraie mesure finale, garder des incidents que le prompt n'a jamais vus (par ex. la session externe, **à ne toucher que pour l'évaluation finale**).
- Les règles ont été écrites d'après la connaissance des types de pannes, sans réglage sur val/test.
- Le modèle des contributions (régression logistique) donne les 5 features ; avec une forêt aléatoire (challenger) l'événement n'aurait pas de contributions et l'agent n'aurait que les mesures.

## Fichiers (tous nouveaux, rien d'existant modifié)
`src/agent/` (`facts.py`, `validate.py`, `llm.py`, `agent.py`, `tracing.py`, `prompt.py`, `evalset.py`, `prompts/diagnostic_v1.md`), `scripts/eval_agent.py`, `scripts/demo_agent.py`, `tests/test_agent.py` (45 tests, faux LLM, sans réseau), `requirements-agent.txt`, `.env.agent.example`.
