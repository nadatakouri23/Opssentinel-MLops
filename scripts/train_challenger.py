#!/usr/bin/env python3
"""Pipeline ML, étape 2 : entraîne le challenger et le trace dans MLflow (rien n'est promu ici).

  1. Entraîne la régression logistique et la forêt (hyperparamètres et seuil choisis sur VAL, comme train_baseline.py).
     Ni `test`, ni `--final`, ni la session externe ne sont lus.
  2. REPRODUCTIBILITÉ : sur le même jeu de données que le champion, la régression logistique réentraînée doit retrouver
     ses métriques de val (même seuil, même PR-AUC, tolérances très faibles). Sinon : échec avec un message clair.
  3. Le challenger = le candidat à la meilleure PR-AUC de val. Il est enregistré comme run MLflow (paramètres, métriques,
     validation des données, modèle avec ses métadonnées), SANS entrer dans le registre.

Le jeton n'est jamais lu ici : MLflow utilise MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD si elles existent.

Exemple (local, base MLflow de test) :
    python scripts/train_challenger.py --tracking-uri sqlite:///tmp/mlflow.db
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.serving.model import load_from_registry  # noqa: E402
from src.training import pipeline as pl           # noqa: E402

DATA = ROOT / "data" / "processed" / "dataset_v2.parquet"
EXPERIMENT = "opssentinel-pipeline-ml"
REGISTERED_NAME = "opssentinel-anomaly-detector"
TRUSTED = ["sklearn.tree._tree.Tree"]


def log(msg=""):
    print(msg, flush=True)


def github_output(key, value):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def run_tags(sha_full, reason):
    keys = {"git_commit": os.environ.get("GITHUB_SHA", ""), "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
            "github_ref": os.environ.get("GITHUB_REF", ""), "declenche_par": os.environ.get("GITHUB_ACTOR", "local")}
    return {**keys, "raison": reason, "dataset_sha256": sha_full, "etape": "pipeline_ml", "role": "challenger",
            "test_evalue": "False", "examen_final": "False"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db"))
    ap.add_argument("--experiment", default=EXPERIMENT)
    ap.add_argument("--validation-json", type=Path, default=None, help="résultat de validate_data.py à joindre au run")
    ap.add_argument("--reason", default=os.environ.get("RAISON") or "manuel")
    ap.add_argument("--out", type=Path, default=ROOT / "ml_out")
    args = ap.parse_args(argv)

    sha_full = hashlib.sha256(args.data.read_bytes()).hexdigest()
    df = pd.read_parquet(args.data)
    log(f"Données : {args.data.name}, {len(df)} lignes, sha256 {sha_full[:16]}")
    p = pl.prepare(df)
    log(f"Lignes éligibles : train {p.tr.sum()}, val {p.va.sum()} ; {len(p.kept)} features gardées")
    cands = pl.train_candidates(p)
    for c in cands.values():
        log(f"  {c.name:22s} PR-AUC val {c.val['pr_auc']:.4f}  seuil {c.thr:+.6f}  réglages essayés {c.grid}")

    champion = load_from_registry(args.tracking_uri, REGISTERED_NAME, "champion")
    champ_pr = float(champion.tags.get("val_pr_auc", "nan"))
    same = champion.tags.get("dataset_sha256") == sha_full and champion.algorithme == "LogisticRegression"
    repro = pl.check_reproducibility(
        cands["regression_logistique"], p.kept,
        {"features": champion.features, "seuil": champion.seuil}, champ_pr, same)
    log(f"Reproductibilité : {'OK' if repro['ok'] else 'ÉCHEC'} - {repro['detail']}")

    import mlflow
    import mlflow.sklearn
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)
    challenger = pl.best_candidate(cands)
    with mlflow.start_run(run_name=f"challenger_{challenger.name}") as run:
        mlflow.set_tags({**run_tags(sha_full, args.reason), "champion_version": champion.version,
                         "reproductibilite": "ok" if repro["ok"] else "echec", "algorithme": challenger.algo,
                         "dataset": args.data.stem})
        mlflow.log_dict(repro, "reproductibilite.json")
        if args.validation_json and args.validation_json.exists():
            mlflow.log_artifact(str(args.validation_json), artifact_path="donnees")
        if not repro["ok"]:
            mlflow.set_tag("verdict", "ECHEC reproductibilite : pipeline arrete")
            log("\nÉCHEC : la régression logistique réentraînée ne retrouve pas le champion.\n  " + repro["detail"] +
                "\nQuelque chose a changé (bibliothèque, graine, code ou données) : rien n'est comparé ni promu.")
            sys.exit(1)
        for c in cands.values():
            for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "fausses_alarmes_par_heure",
                      "detectes", "incidents"):
                mlflow.log_metric(f"{c.name}_val_{k}", c.val[k])
        mlflow.log_dict({c.name: c.grid for c in cands.values()}, "reglages_essayes.json")
        mlflow.log_params({**{k: str(v) for k, v in challenger.params.items()}, "n_features": len(p.kept),
                           "seuil": repr(challenger.thr), "seed": pl.SEED, "choisi": challenger.name})
        for k in ("pr_auc", "fausses_alarmes_par_heure", "detectes", "incidents"):
            mlflow.log_metric(f"val_{k}", challenger.val[k])
        config = pl.model_config(challenger, p.kept)
        mlflow.log_dict(config, "config.json")
        info = mlflow.sklearn.log_model(challenger.pipe, name="model", input_example=p.X[p.kept].head(5), metadata=config,
                                        skops_trusted_types=TRUSTED)
        summary = {"run_id": run.info.run_id, "experiment": args.experiment, "model_uri": info.model_uri,
                   "algorithme": challenger.algo, "seuil": challenger.thr, "val": challenger.val,
                   "dataset_sha256": sha_full, "champion_version": champion.version}
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "challenger.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        mlflow.log_artifact(str(args.out / "challenger.json"))
        log(f"\nChallenger : {challenger.name} (PR-AUC val {challenger.val['pr_auc']:.4f}), run MLflow {run.info.run_id}")
        github_output("run_id", run.info.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
