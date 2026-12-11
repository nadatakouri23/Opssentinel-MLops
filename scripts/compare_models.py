#!/usr/bin/env python3
"""Pipeline ML, étape 3 : champion contre challenger sur le MÊME val, test de scénario, compatibilité avec l'API.

Ce script ne promeut rien et ne modifie ni le registre ni l'alias « champion » : il rend un verdict
(éligible ou non) et le trace dans le run MLflow du challenger. Un verdict « non éligible » est un résultat normal
(le script se termine alors avec succès) ; seule une erreur technique le fait échouer.

Les 4 conditions (src/training/pipeline.py, constantes visibles) :
  1. PR-AUC de val du challenger >= celle du champion + 0,01
  2. fausses alarmes par heure du challenger <= celles du champion
  3. test de scénario sur val : au moins 10 incidents détectés sur 12, au plus 6 fausses alarmes par heure
  4. compatibilité avec l'API : configuration acceptée par `check_config`, modèle rechargé depuis MLflow qui redonne
     exactement les scores de l'entraînement, scores finis (`LoadedModel.score`)

Exemple : python scripts/compare_models.py --run-id <identifiant du run du challenger>
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.serving.model import LoadedModel, ModelError, check_config, load_from_registry  # noqa: E402
from src.training import pipeline as pl                                                   # noqa: E402

DATA = ROOT / "data" / "processed" / "dataset_v2.parquet"
REGISTERED_NAME = "opssentinel-anomaly-detector"
SCORE_TOL = 1e-9


def log(msg=""):
    print(msg, flush=True)


def github_output(key, value):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def load_challenger(run_id, model_uri):
    """Le challenger tel que l'API le chargerait : modèle + métadonnées enregistrés dans le run."""
    import mlflow.models
    import mlflow.sklearn
    config = dict(mlflow.models.get_model_info(model_uri).metadata or {})
    check_config(config)
    pipe = mlflow.sklearn.load_model(model_uri)
    return LoadedModel(pipe=pipe, features=list(config["features"]), seuil=float(config["seuil"]),
                       score_kind=config["score"], k_alarme=int(config["alarme_k_lignes"]),
                       version="challenger", alias="-", algorithme=str(config.get("algorithme", "?")))


def api_compatibility(model: LoadedModel, X_val: pd.DataFrame, expected: dict):
    """(ok, détail) : le modèle rechargé se comporte comme celui de l'entraînement et sait scorer comme l'API."""
    problems = []
    s = model.score(X_val)
    if s.shape != (len(X_val),) or not np.isfinite(s).all():
        problems.append("scores absents ou non finis")
    if abs(model.seuil - expected["seuil"]) > SCORE_TOL:
        problems.append(f"seuil rechargé {model.seuil!r} différent de {expected['seuil']!r}")
    return (not problems), "; ".join(problems) if problems else \
        f"{model.algorithme}, {len(model.features)} features, scores finis, seuil identique à l'entraînement"


def render_report(run_id, champion, challenger, verdict, champ_version):
    rows = [("PR-AUC val", f"{champion['pr_auc']:.4f}", f"{challenger['pr_auc']:.4f}"),
            ("Fausses alarmes par heure (val)", f"{champion['fausses_alarmes_par_heure']:.2f}",
             f"{challenger['fausses_alarmes_par_heure']:.2f}"),
            ("Incidents détectés (val)", f"{champion['detectes']}/{champion['incidents']}",
             f"{challenger['detectes']}/{challenger['incidents']}")]
    out = ["## Pipeline ML : champion contre challenger", "", f"Run MLflow du challenger : `{run_id}` ; "
           f"champion = version {champ_version} du registre.", "", "| | Champion | Challenger |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    out += ["", "### Conditions de promotion", ""]
    out += [f"- {'[OK]' if c['ok'] else '[ÉCHEC]'} {c['nom']} : {c['detail']}" for c in verdict["conditions"]]
    out += ["", f"**{verdict['verdict']}**", "",
            "Rien n'a été promu : l'alias « champion » n'a pas bougé."]
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db"))
    ap.add_argument("--out", type=Path, default=ROOT / "ml_out")
    args = ap.parse_args(argv)

    import mlflow
    mlflow.set_tracking_uri(args.tracking_uri)
    saved = mlflow.artifacts.load_dict(f"runs:/{args.run_id}/challenger.json")
    df = pd.read_parquet(args.data)
    p = pl.prepare(df)
    X_val, D_val = p.X[p.va], p.D[p.va]

    challenger_model = load_challenger(args.run_id, saved["model_uri"])
    champion_model = load_from_registry(args.tracking_uri, REGISTERED_NAME, "champion")
    log(f"Champion : version {champion_model.version} ({champion_model.algorithme}) ; "
        f"challenger : {challenger_model.algorithme} (run {args.run_id})")

    ch = pl.val_summary(D_val, challenger_model.score(X_val), challenger_model.seuil, "challenger")
    ok, detail = api_compatibility(challenger_model, X_val, saved)
    if abs(ch["pr_auc"] - saved["val"]["pr_auc"]) > SCORE_TOL:      # rechargé = entraîné, au chiffre près
        ok, detail = False, f"PR-AUC rechargée {ch['pr_auc']!r} différente de celle de l'entraînement {saved['val']['pr_auc']!r}"
    ch_champ = pl.val_summary(D_val, champion_model.score(X_val), champion_model.seuil, "champion")
    verdict = pl.decide(ch_champ, ch, ok, detail)

    args.out.mkdir(parents=True, exist_ok=True)
    report = render_report(args.run_id, ch_champ, ch, verdict, champion_model.version)
    result = {"run_id": args.run_id, "champion_version": champion_model.version, "champion": ch_champ, "challenger": ch,
              **verdict}
    (args.out / "verdict.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "rapport.md").write_text(report, encoding="utf-8")
    log("\n" + report)

    with mlflow.start_run(run_id=args.run_id):
        for k in ("pr_auc", "fausses_alarmes_par_heure", "detectes", "incidents"):
            mlflow.log_metric(f"champion_val_{k}", ch_champ[k])
        for i, c in enumerate(verdict["conditions"], 1):
            mlflow.log_metric(f"condition_{i}_ok", 1.0 if c["ok"] else 0.0)
        mlflow.log_metric("eligible", 1.0 if verdict["eligible"] else 0.0)
        mlflow.set_tags({"verdict": verdict["verdict"], "eligible": str(verdict["eligible"]),
                         "champion_version": champion_model.version, "promu": "False"})
        mlflow.log_artifact(str(args.out / "verdict.json"))
        mlflow.log_artifact(str(args.out / "rapport.md"))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    github_output("eligible", str(verdict["eligible"]).lower())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ModelError as e:
        sys.exit(f"Erreur du modèle : {e}")
