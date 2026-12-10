#!/usr/bin/env python3
"""Test de compatibilité : le serveur MLflow de DagsHub accepte-t-il ce que fait notre code avec MLflow 3.18 ?

Il rejoue, avec un modèle JOUET (aucune donnée du projet) et des noms jetables, tout ce que le registre doit faire :
  1. se connecter et s'authentifier          5. étiquettes de version
  2. créer un run, des paramètres, une métrique, un fichier   6. alias (champion)
  3. enregistrer un modèle scikit-learn (log_model, MLflow 3)  7. recharger par alias + lire les métadonnées
  4. versionner dans le registre                               8. scores rechargés identiques à l'original
Puis il SUPPRIME tout ce qu'il a créé (modèle enregistré, runs, expérience). Les vrais noms du projet
(« opssentinel-anomaly-detector », « opssentinel-registry ») ne sont jamais utilisés ni modifiés.

Le jeton n'est jamais affiché, jamais écrit dans un fichier. Deux façons de le fournir :
  - variables d'environnement MLFLOW_TRACKING_USERNAME et MLFLOW_TRACKING_PASSWORD (le jeton), ou
  - saisie masquée au lancement (rien ne s'affiche quand on tape) :   python scripts/check_dagshub_mlflow.py

Chaque étape est tentée même si la précédente échoue, pour obtenir la carte complète de ce qui est supporté.
"""
import argparse
import getpass
import os
import sys
import time
import traceback
import uuid

URL_DEFAUT = "https://dagshub.com/nadatakouri23/Opssentinel-MLops.mlflow"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "60")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")

RESULTS = []      # (étape, ok, détail)


def step(name):
    """Décorateur : exécute l'étape, note le résultat, n'interrompt jamais le test."""
    def wrap(fn):
        def run(*a, **k):
            t = time.time()
            try:
                detail = fn(*a, **k) or ""
                RESULTS.append((name, True, str(detail)))
                print(f"  OK     {name}  ({time.time() - t:.1f} s) {detail}", flush=True)
                return True
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
                RESULTS.append((name, False, msg))
                print(f"  ÉCHEC  {name}  ({time.time() - t:.1f} s)\n         {msg}", flush=True)
                if os.environ.get("CHECK_DEBUG"):
                    traceback.print_exc()
                return False
        return run
    return wrap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=URL_DEFAUT)
    args = ap.parse_args()

    if not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        if not sys.stdin.isatty():
            sys.exit("Pas de jeton : définir MLFLOW_TRACKING_PASSWORD ou lancer ce script dans un terminal interactif.")
        os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ.get("MLFLOW_TRACKING_USERNAME") or input("Nom d'utilisateur DagsHub : ").strip()
        os.environ["MLFLOW_TRACKING_PASSWORD"] = getpass.getpass("Jeton DagsHub (saisie masquée) : ").strip()
    if not os.environ.get("MLFLOW_TRACKING_USERNAME"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = input("Nom d'utilisateur DagsHub : ").strip()

    import mlflow
    import mlflow.sklearn
    import numpy as np
    from mlflow import MlflowClient
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    mlflow.set_tracking_uri(args.url)
    client = MlflowClient()
    suffix = uuid.uuid4().hex[:8]
    exp_name, model_name = f"compat-test-{suffix}", f"compat-test-model-{suffix}"
    print(f"MLflow client {mlflow.__version__} -> {args.url}\nNoms jetables : {exp_name} / {model_name}\n")

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] + 0.3 * rng.normal(size=60) > 0).astype(int)
    pipe = Pipeline([("normalisation", StandardScaler()), ("modele", LogisticRegression())]).fit(X, y)
    state = {}

    @step("1. connexion et authentification (liste des expériences)")
    def s1():
        exps = client.search_experiments(max_results=5)
        return f"{len(exps)} expérience(s) visibles"
    @step("1b. version du serveur (/version)")
    def s1b():
        import requests
        if not args.url.startswith("http"):
            return "ignorée (l'adresse n'est pas un serveur HTTP)"
        r = requests.get(args.url.rstrip("/") + "/version", auth=(os.environ["MLFLOW_TRACKING_USERNAME"], os.environ["MLFLOW_TRACKING_PASSWORD"]), timeout=30)
        return f"HTTP {r.status_code} {r.text[:40]!r}"
    @step("2. créer une expérience et un run (paramètre, métrique, étiquette, fichier)")
    def s2():
        state["exp"] = client.create_experiment(exp_name)
        run = client.create_run(state["exp"])
        state["run"] = run.info.run_id
        client.log_param(state["run"], "C", "1.0")
        client.log_metric(state["run"], "val_pr_auc", 0.5)
        client.set_tag(state["run"], "etape", "compat")
        client.log_dict(state["run"], {"seuil": -0.35, "features": ["a", "b"]}, "config.json")
        cfg = mlflow.artifacts.load_dict(f"runs:/{state['run']}/config.json")
        assert cfg["seuil"] == -0.35
        return "fichier envoyé puis relu"
    @step("3. log_model (MLflow 3) + enregistrement dans le registre")
    def s3():
        mlflow.set_experiment(experiment_id=state["exp"])
        with mlflow.start_run(run_id=state["run"]):
            info = mlflow.sklearn.log_model(pipe, name="model", registered_model_name=model_name,
                                            input_example=X[:3], metadata={"seuil": -0.35, "alarme_k_lignes": 3},
                                            skops_trusted_types=["sklearn.tree._tree.Tree"])
        state["version"] = str(info.registered_model_version)
        return f"version {state['version']}"
    @step("4. étiquettes de version")
    def s4():
        for k, v in {"git_commit": "abc123", "dataset_sha256": "def456", "seuil": "-0.35"}.items():
            client.set_model_version_tag(model_name, state["version"], k, v)
        tags = client.get_model_version(model_name, state["version"]).tags
        assert tags["git_commit"] == "abc123"
        return f"{len(tags)} étiquettes relues"
    @step("5. alias « champion » et « challenger »")
    def s5():
        client.set_registered_model_alias(model_name, "champion", state["version"])
        client.set_registered_model_alias(model_name, "challenger", state["version"])
        mv = client.get_model_version_by_alias(model_name, "champion")
        assert str(mv.version) == state["version"]
        return "alias posés et relus"
    @step("6. recharger par alias (models:/nom@champion)")
    def s6():
        state["loaded"] = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
        return type(state["loaded"]).__name__
    @step("7. lire les métadonnées du modèle (get_model_info)")
    def s7():
        md = mlflow.models.get_model_info(f"models:/{model_name}@champion").metadata
        assert md["seuil"] == -0.35 and md["alarme_k_lignes"] == 3
        return "métadonnées identiques"
    @step("8. scores rechargés identiques à l'original")
    def s8():
        d = float(np.max(np.abs(state["loaded"].decision_function(X) - pipe.decision_function(X))))
        assert d == 0.0, f"écart {d}"
        return "écart maximal 0.0"
    @step("9. nettoyage : suppression de tout ce que ce test a créé")
    def s9():
        errs = []
        for fn in (lambda: client.delete_registered_model(model_name),
                   lambda: client.delete_run(state["run"]) if "run" in state else None,
                   lambda: client.delete_experiment(state["exp"]) if "exp" in state else None):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                errs.append(f"{type(e).__name__}: {str(e)[:80]}")
        if errs:
            raise RuntimeError("suppression incomplète, à retirer à la main sur DagsHub : " + " | ".join(errs) + f" [{exp_name}, {model_name}]")
        return "modèle, run et expérience supprimés"

    for f in (s1, s1b, s2, s3, s4, s5, s6, s7, s8):
        f()
    s9()

    ok = [r for r in RESULTS if r[1]]
    print(f"\nRÉSUMÉ : {len(ok)}/{len(RESULTS)} étapes réussies")
    for name, passed, detail in RESULTS:
        print(f"  {'OK   ' if passed else 'ÉCHEC'}  {name}")
    sys.exit(0 if len(ok) == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
