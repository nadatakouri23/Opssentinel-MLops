#!/usr/bin/env python3
"""Copie le registre MLflow local (mlruns/mlflow.db) vers le serveur MLflow de DagsHub, puis vérifie la copie.

Pourquoi une COPIE et pas un réentraînement : ce sont exactement les mêmes objets modèles (mêmes seuils, mêmes
coefficients), et les étiquettes gardent leur vraie provenance (commit Git, versions DVC, sha256 des données qui ont
produit le modèle). Rien n'est réentraîné, rien n'est réglé, `test_externe` n'est jamais lu.

Ce que fait le script
  1. lit le registre LOCAL en lecture seule : `champion` (version 1) puis `challenger` (version 2) ;
  2. refuse de continuer si le registre DagsHub contient déjà ce modèle (jamais de doublon, jamais d'écrasement) ;
  3. sur DagsHub : un run par modèle (mêmes paramètres, mêmes métriques de val, `config.json`), `log_model`,
     mêmes étiquettes de version + deux étiquettes de migration, puis l'alias ;
  4. recharge chaque modèle DEPUIS DagsHub par son alias et contrôle : même configuration, mêmes étiquettes,
     seuils identiques à docs/examen_final.json, et scores IDENTIQUES à ceux du modèle local sur `val` de dataset_v2.

Le jeton n'est jamais affiché ni écrit : variables MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD, ou saisie
masquée au lancement.

    python scripts/migrate_registry_to_dagshub.py --dry-run       # lit et vérifie, n'écrit rien
    python scripts/migrate_registry_to_dagshub.py                 # copie, puis contrôle
    python scripts/migrate_registry_to_dagshub.py --verify-only   # refait seulement le contrôle
"""
import argparse
import getpass
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "120")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
SRC_URI = f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}"
DST_URI = "https://dagshub.com/nadatakouri23/Opssentinel-MLops.mlflow"
NAME = "opssentinel-anomaly-detector"
EXPERIMENT = "opssentinel-registry"
ROLES = [("champion", "regression_logistique"), ("challenger", "random_forest")]      # dans cet ordre : versions 1 et 2
TRUSTED = ["sklearn.tree._tree.Tree"]
LINK_TAGS = ("git_commit", "git_dirty", "dvc_data_raw_md5", "dvc_data_processed_md5", "dvc_remote", "dataset",
             "dataset_sha256", "seed")


def log(msg=""):
    print(msg, flush=True)


def ensure_credentials(uri):
    if not uri.startswith("http"):
        return
    if not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        if not sys.stdin.isatty():
            sys.exit("Pas de jeton : définir MLFLOW_TRACKING_PASSWORD ou lancer ce script dans un terminal interactif.")
        os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ.get("MLFLOW_TRACKING_USERNAME") or input("Nom d'utilisateur DagsHub : ").strip()
        os.environ["MLFLOW_TRACKING_PASSWORD"] = getpass.getpass("Jeton DagsHub (saisie masquée) : ").strip()
    if not os.environ.get("MLFLOW_TRACKING_USERNAME"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = input("Nom d'utilisateur DagsHub : ").strip()


def read_source(mlflow, MlflowClient):
    """Tout ce qu'il faut copier, lu dans le registre local (rien n'y est modifié)."""
    from mlflow.models import Model
    mlflow.set_tracking_uri(SRC_URI)
    client = MlflowClient(tracking_uri=SRC_URI, registry_uri=SRC_URI)
    out = {}
    for alias, label in ROLES:
        mv = client.get_model_version_by_alias(NAME, alias)
        uri = f"models:/{NAME}@{alias}"
        path = mlflow.artifacts.download_artifacts(artifact_uri=uri)
        config = dict(mlflow.models.get_model_info(uri).metadata)
        run = client.get_run(dict(mv.tags)["run_id"])
        out[alias] = dict(
            label=label, version=str(mv.version), tags=dict(mv.tags), config=config,
            pipe=mlflow.sklearn.load_model(uri), input_example=Model.load(path).load_input_example(path),
            params=dict(run.data.params), metrics=dict(run.data.metrics),
            run_tags={k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")})
        log(f"   source : {alias:10s} version {mv.version}  ({label}, {len(config['features'])} features, seuil {config['seuil']:+.10f})")
    return out


def write_destination(src, dst_uri, mlflow, MlflowClient):
    mlflow.set_tracking_uri(dst_uri)
    client = MlflowClient(tracking_uri=dst_uri, registry_uri=dst_uri)
    exp = client.get_experiment_by_name(EXPERIMENT)
    exp_id = exp.experiment_id if exp else client.create_experiment(EXPERIMENT)
    for alias, _ in ROLES:
        s = src[alias]
        with mlflow.start_run(experiment_id=exp_id, run_name=f"migration_{s['label']}") as run:
            mlflow.set_tags({**{k: v for k, v in s["run_tags"].items()},
                             "etape": "migration", "migre_depuis": f"registre local mlruns, version {s['version']}"})
            mlflow.log_params(s["params"])
            for k, v in s["metrics"].items():
                mlflow.log_metric(k, v)
            mlflow.log_dict(s["config"], "config.json")
            info = mlflow.sklearn.log_model(s["pipe"], name="model", registered_model_name=NAME, input_example=s["input_example"],
                                            metadata=s["config"], skops_trusted_types=TRUSTED)
        version = str(info.registered_model_version)
        tags = {**s["tags"], "run_id": run.info.run_id, "run_id_local": s["tags"]["run_id"],
                "migre_depuis": f"registre local mlruns, version {s['version']}"}
        for k, v in tags.items():
            client.set_model_version_tag(NAME, version, k, str(v))
        client.set_registered_model_alias(NAME, alias, version)
        log(f"   copié  : {alias:10s} -> destination, version {version}")
        if version != s["version"]:
            log(f"   ATTENTION : numéro de version différent (local {s['version']}, DagsHub {version})")


def verify(src, dst_uri, mlflow):
    """Recharge depuis DagsHub et compare avec le registre local. Retourne la liste des problèmes."""
    import numpy as np
    import pandas as pd
    import train_baseline as tb            # mêmes features que l'entraînement (code partagé)
    problems = []
    mlflow.set_tracking_uri(dst_uri)
    from mlflow import MlflowClient
    client = MlflowClient(tracking_uri=dst_uri, registry_uri=dst_uri)

    data_path = ROOT / tb.DATA
    sha = __import__("hashlib").sha256(data_path.read_bytes()).hexdigest()
    if sha[:16] != tb.DATA_SHA:
        sys.exit(f"dataset_v2 a changé (attendu {tb.DATA_SHA}, trouvé {sha[:16]}).")
    df = pd.read_parquet(data_path).sort_values("epoch").reset_index(drop=True)
    X_all, elig = tb.build_features(df)
    val = (df.split == "val").to_numpy() & elig                    # uniquement `val` : jamais test, jamais test_externe
    reference = json.loads((ROOT / "docs" / "examen_final.json").read_text(encoding="utf-8"))["modeles"]
    log(f"   contrôle des scores sur {int(val.sum())} lignes de val (dataset_v2)")

    for alias, _ in ROLES:
        s = src[alias]
        uri = f"models:/{NAME}@{alias}"
        mv = client.get_model_version_by_alias(NAME, alias)
        info = mlflow.models.get_model_info(uri)
        if dict(info.metadata) != s["config"]:
            problems.append(f"{alias} : configuration différente de la source")
        for k in LINK_TAGS + ("algorithme", "role", "seuil", "score", "val_pr_auc"):
            if dict(mv.tags).get(k) != s["tags"].get(k):
                problems.append(f"{alias} : étiquette « {k} » différente ({dict(mv.tags).get(k)!r} / {s['tags'].get(k)!r})")
        ref = reference[s["label"]]["seuil"]
        if abs(s["config"]["seuil"] - ref) > 1e-9 or abs(float(dict(mv.tags)["seuil"]) - ref) > 1e-9:
            problems.append(f"{alias} : seuil différent de docs/examen_final.json")
        loaded = mlflow.sklearn.load_model(uri)
        Xv = X_all.loc[val, s["config"]["features"]]
        if s["config"]["score"] == "decision_function":
            a, b = s["pipe"].decision_function(Xv), loaded.decision_function(Xv)
        else:
            a, b = s["pipe"].predict_proba(Xv)[:, 1], loaded.predict_proba(Xv)[:, 1]
        diff = float(np.max(np.abs(a - b)))
        log(f"   {alias:10s} version {mv.version} rechargée depuis la destination : écart maximal de score {diff:.1e}, "
            f"seuil {s['config']['seuil']:+.10f} (examen_final {ref:+.10f})")
        if diff > 0.0:
            problems.append(f"{alias} : scores différents (écart {diff:.3e})")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="lit la source et le contrôle de destination, n'écrit rien")
    ap.add_argument("--verify-only", action="store_true", help="refait seulement le contrôle (rien n'est écrit)")
    ap.add_argument("--dst-uri", default=DST_URI, help="(tests) autre destination, par ex. sqlite:///fichier.db")
    args = ap.parse_args()

    ensure_credentials(args.dst_uri)
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    log(f"Source : {SRC_URI}\nDestination : {args.dst_uri}\n")
    log("1. Lecture du registre local")
    src = read_source(mlflow, MlflowClient)

    dst = MlflowClient(tracking_uri=args.dst_uri, registry_uri=args.dst_uri)
    existing = dst.search_model_versions(f"name='{NAME}'")
    if args.verify_only:
        if not existing:
            sys.exit(f"Rien à contrôler : « {NAME} » n'existe pas sur la destination.")
    elif existing:
        sys.exit(f"Refus : « {NAME} » a déjà {len(existing)} version(s) sur la destination. "
                 "Aucun doublon, aucun écrasement. (Utiliser --verify-only pour contrôler l'existant.)")

    if not (args.dry_run or args.verify_only):
        log("\n2. Copie vers la destination")
        write_destination(src, args.dst_uri, mlflow, MlflowClient)
    else:
        log("\n2. Copie : ignorée (" + ("--dry-run : rien n'est écrit" if args.dry_run else "--verify-only") + ")")
    if args.dry_run:
        log("\n[dry-run] la source est lisible et la destination est vide : la copie peut être lancée.")
        return

    log("\n3. Contrôle depuis la destination")
    problems = verify(src, args.dst_uri, mlflow)
    if problems:
        log("\nÉCHEC du contrôle :")
        for p in problems:
            log("   - " + p)
        sys.exit(1)
    log("\nOK : configuration, étiquettes, seuils et scores IDENTIQUES entre le registre local et la destination.")


if __name__ == "__main__":
    main()
