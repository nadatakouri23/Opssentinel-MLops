#!/usr/bin/env python3
"""Enregistre les modèles de la baseline dans le Model Registry MLflow (champion / challenger).

Ce que fait le script
  1. Réentraîne, SANS AUCUN RÉGLAGE, les deux modèles retenus avec exactement les mêmes données (dataset_v2, train),
     les mêmes paramètres et la même graine que le run officiel de train_baseline.py :
       - regression_logistique (C = 1, classes équilibrées)      -> alias « champion »
       - random_forest (300 arbres, min_samples_leaf = 1)        -> alias « challenger »
     Le seuil de chaque modèle est choisi sur VAL, comme avant.
  2. REFUSE d'enregistrer si les seuils obtenus ne sont pas identiques à ceux de docs/examen_final.json
     (preuve que ce sont bien les mêmes modèles). `test_externe` n'est JAMAIS lu par ce script.
  3. Enregistre un objet unique par modèle : normalisation + modèle (Pipeline scikit-learn), avec la liste
     des features et le seuil dans ses métadonnées.
  4. Lie chaque version au commit Git exact et à la version DVC des données (étiquettes de la version).
  5. Recharge les modèles depuis le registre (alias) et vérifie qu'ils redonnent les mêmes scores.

Le script refuse de tourner si des fichiers suivis par Git sont modifiés (sinon le commit noté serait faux)
ou si les données ne correspondent plus à data/*.dvc.

Exemples :
    python scripts/register_models.py --dry-run     # entraîne et contrôle, n'enregistre rien
    python scripts/register_models.py               # enregistre dans mlruns/mlflow.db
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_baseline as tb          # mêmes features, même déduplication, même choix de seuil

REGISTERED_NAME = "opssentinel-anomaly-detector"
EXPERIMENT = "opssentinel-registry"
TRACKING_URI = "sqlite:///mlruns/mlflow.db"
SEED = 20261207                       # graine du run officiel
TRUSTED = ["sklearn.tree._tree.Tree"]  # types acceptés au rechargement (format skops)


def log(msg=""):
    print(msg, flush=True)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def dvc_md5(path):
    m = re.search(r"md5:\s*([0-9a-f]+)", Path(path).read_text(encoding="utf-8"))
    if not m:
        sys.exit(f"Empreinte DVC introuvable dans {path}")
    return m.group(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="entraîne et contrôle, n'enregistre rien")
    ap.add_argument("--allow-dirty", action="store_true", help="(tests seulement) accepte un dépôt Git modifié")
    ap.add_argument("--tracking-uri", default=TRACKING_URI)
    ap.add_argument("--artifact-root", default=None, help="(tests seulement) dossier des artefacts")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    os.chdir(root)

    # ---------------------------------------------------------------- 1. liens Git et DVC
    commit = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain").splitlines()
    dvc = subprocess.run([sys.executable, "-m", "dvc", "status"], capture_output=True, text=True)
    dvc_ok = "up to date" in dvc.stdout.lower()
    log(f"Commit Git : {commit[:10]}   |   fichiers modifiés ou non suivis : {len(dirty)}   |   DVC à jour : {dvc_ok}")
    if (dirty or not dvc_ok) and not (args.dry_run or args.allow_dirty):
        for line in dirty:
            log("   " + line)
        sys.exit("Refus : le dépôt doit être propre (tout commité) et les données conformes à data/*.dvc.\n"
                 "Sinon le commit et la version DVC notés dans le registre seraient faux.")
    git_dirty = bool(dirty) or not dvc_ok
    dvc_raw, dvc_processed = dvc_md5("data/raw.dvc"), dvc_md5("data/processed.dvc")
    remote = re.search(r"url\s*=\s*(\S+)", Path(".dvc/config").read_text(encoding="utf-8")).group(1)

    # ---------------------------------------------------------------- 2. mêmes données, mêmes features
    sha_full = hashlib.sha256(Path(tb.DATA).read_bytes()).hexdigest()
    if sha_full[:16] != tb.DATA_SHA:
        sys.exit(f"dataset_v2 a changé (attendu {tb.DATA_SHA}, trouvé {sha_full[:16]}).")
    df = pd.read_parquet(tb.DATA).sort_values("epoch").reset_index(drop=True)
    X_all, elig = tb.build_features(df)
    D, X = df[elig].reset_index(drop=True), X_all[elig].reset_index(drop=True)
    tr, va = (D.split == "train").values, (D.split == "val").values
    y = D.y_anomaly.values
    kept, _ = tb.dedupe(X[tr], tb.priority_order(list(X.columns)))
    Xk = X[kept]
    log(f"dataset_v2 (sha256 {sha_full[:16]}) : train {tr.sum()} lignes, val {va.sum()} lignes, {len(kept)} features")

    # ---------------------------------------------------------------- 3. les deux modèles (aucun réglage)
    specs = {
        "regression_logistique": dict(
            alias="champion", algo="LogisticRegression", score="decision_function",
            pipe=Pipeline([("normalisation", StandardScaler()),
                           ("modele", LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED))]),
            params={"C": 1.0, "class_weight": "balanced", "max_iter": 5000}),
        "random_forest": dict(
            alias="challenger", algo="RandomForestClassifier", score="predict_proba[:, 1]",
            pipe=Pipeline([("modele", RandomForestClassifier(n_estimators=300, min_samples_leaf=1, class_weight="balanced_subsample",
                                                             random_state=SEED, n_jobs=-1))]),
            params={"n_estimators": 300, "min_samples_leaf": 1, "class_weight": "balanced_subsample"}),
    }
    reference = json.loads(Path("docs/examen_final.json").read_text(encoding="utf-8"))["modeles"]

    def score(spec, data):
        p = spec["pipe"]
        return p.decision_function(data) if spec["score"] == "decision_function" else p.predict_proba(data)[:, 1]

    for name, s in specs.items():
        s["pipe"].fit(Xk[tr], y[tr])
        sc = score(s, Xk)
        s["thr"] = tb.pick_threshold(y[va], sc[va])
        ev, _ = tb.evaluate(name, D[va], sc[va], s["thr"])
        s["val"] = {**ev["row"], "fausses_alarmes_par_heure": ev["fausses_alarmes_par_heure"]}
        ref = reference[name]["seuil"]
        same = abs(s["thr"] - ref) < 1e-9
        log(f"{name:22s} seuil {s['thr']:+.10f}  (run officiel {ref:+.10f})  -> {'identique' if same else 'DIFFÉRENT'}"
            f"   PR-AUC val {s['val']['pr_auc']:.3f}   fausses al./h val {s['val']['fausses_alarmes_par_heure']:.1f}")
        if not same:
            sys.exit(f"Refus : le seuil de {name} diffère du run officiel, ce n'est pas le même modèle.")
    if args.dry_run:
        log("\n[dry-run] contrôles passés, rien n'a été enregistré.")
        return

    # ---------------------------------------------------------------- 4. enregistrement
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    if client.search_model_versions(f"name='{REGISTERED_NAME}'"):
        sys.exit(f"« {REGISTERED_NAME} » a déjà des versions : je n'enregistre pas en double.")
    exp = client.get_experiment_by_name(EXPERIMENT)
    exp_id = exp.experiment_id if exp else client.create_experiment(EXPERIMENT, artifact_location=args.artifact_root)
    link = {"git_commit": commit, "git_dirty": str(git_dirty), "dvc_data_raw_md5": dvc_raw,
            "dvc_data_processed_md5": dvc_processed, "dvc_remote": remote, "dataset": "dataset_v2",
            "dataset_sha256": sha_full, "seed": str(SEED)}
    versions = {}
    for name, s in specs.items():
        config = {"features": kept, "seuil": s["thr"], "score": s["score"], "alarme_k_lignes": tb.K_ALARM,
                  "pas_s": tb.STEP, "algorithme": s["algo"], "parametres": s["params"]}
        with mlflow.start_run(experiment_id=exp_id, run_name=f"enregistrement_{name}") as run:
            mlflow.set_tags({**link, "etape": "registre"})
            mlflow.log_params({**{k: str(v) for k, v in s["params"].items()}, "n_features": len(kept),
                               "seuil": s["thr"], "seed": SEED})
            for k, v in s["val"].items():
                mlflow.log_metric(f"val_{k}", v)
            mlflow.log_dict(config, "config.json")
            info = mlflow.sklearn.log_model(s["pipe"], name="model", registered_model_name=REGISTERED_NAME,
                                            input_example=Xk.head(5), metadata=config, skops_trusted_types=TRUSTED)
        version = str(info.registered_model_version)
        for k, v in {**link, "algorithme": s["algo"], "role": s["alias"], "seuil": s["thr"], "score": s["score"],
                     "val_pr_auc": round(s["val"]["pr_auc"], 4), "run_id": run.info.run_id}.items():
            client.set_model_version_tag(REGISTERED_NAME, version, k, str(v))
        client.set_registered_model_alias(REGISTERED_NAME, s["alias"], version)
        versions[name] = version
        log(f"Enregistré : {REGISTERED_NAME} version {version} ({name}) -> alias « {s['alias']} »")

    # ---------------------------------------------------------------- 5. rechargement depuis le registre
    log("\nContrôle : rechargement par alias et comparaison des scores sur val")
    for name, s in specs.items():
        loaded = mlflow.sklearn.load_model(f"models:/{REGISTERED_NAME}@{s['alias']}")
        spec = {**s, "pipe": loaded}
        diff = float(np.max(np.abs(score(spec, Xk[va]) - score(s, Xk[va]))))
        log(f"   @{s['alias']:10s} version {versions[name]}  écart maximal de score : {diff:.2e}")
        if diff > 1e-9:
            sys.exit("Le modèle rechargé ne donne pas les mêmes scores : à examiner avant tout usage.")
    log("\nRegistre : mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   (puis http://localhost:5000)")


if __name__ == "__main__":
    main()
