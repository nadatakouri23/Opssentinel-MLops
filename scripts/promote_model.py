#!/usr/bin/env python3
"""Promotion du challenger en champion (SEUL script du pipeline qui écrit dans le registre, avec register_models.py).

Il n'est lancé que par le job « promotion » de .github/workflows/pipeline-ml.yml, après APPROBATION HUMAINE
(environnement GitHub « production »). Il ne décide rien : il refuse tout run dont le verdict n'est pas « éligible ».

Étapes (la première qui échoue arrête tout, l'alias « champion » n'a alors pas bougé) :
  1. relit le verdict du run MLflow (éligible, pas déjà promu) et vérifie que le champion n'a PAS changé depuis la
     comparaison (sinon le verdict portait sur un autre champion) ;
  2. recontrôle la compatibilité avec l'API (check_config) et enregistre le challenger comme nouvelle version ;
  3. recharge cette version depuis le registre : mêmes scores que le modèle du run, sinon refus ;
  4. étiquette l'ancienne version « ancien_champion », puis déplace l'alias « champion » ;
  5. recharge le champion par son alias ; au moindre écart l'alias est REMIS sur l'ancienne version ;
  6. note la promotion dans le run MLflow.

Aucune version n'est jamais supprimée. L'API ne relit le registre qu'au démarrage : la redémarrer après une promotion.

--essai : répétition sur un modèle JETABLE « opssentinel-anomaly-detector-essai » (copie du champion), pour tester
l'approbation, les droits et le déplacement d'alias sans toucher au vrai registre ; le verdict n'est pas exigé et le
modèle jetable est supprimé à la fin (seulement s'il a été créé par ce script).

Exemple : python scripts/promote_model.py --run-id <run du challenger> [--essai]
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

REGISTERED_NAME = "opssentinel-anomaly-detector"
ESSAI_SUFFIX = "-essai"
ESSAI_EXPERIMENT = "opssentinel-essai-promotion"
TRUSTED = ["sklearn.tree._tree.Tree"]
PIP_REQUIREMENTS = None      # None : MLflow les déduit (lent) ; les tests imposent une liste pour aller vite
SCORE_TOL = 1e-9
LINEAGE_TAGS = ("git_commit", "dataset", "dataset_sha256", "github_run_id")


class PromotionError(RuntimeError):
    """Promotion refusée : l'alias « champion » n'a pas bougé (ou a été remis en place)."""


def log(msg=""):
    print(msg, flush=True)


def _scores(pipe, config, X):
    model = LoadedModel(pipe=pipe, features=list(config["features"]), seuil=float(config["seuil"]),
                        score_kind=config["score"], k_alarme=int(config["alarme_k_lignes"]))
    return model.score(X)


def seed_essai(client, real_name, essai_name):
    """Crée le modèle jetable : une copie du champion actuel, avec l'alias « champion »."""
    import mlflow
    import mlflow.models
    import mlflow.sklearn
    try:
        existing = client.get_registered_model(essai_name)
    except Exception:  # noqa: BLE001 - absent : cas normal
        existing = None
    if existing is not None:
        if existing.tags.get("cree_par") != "pipeline-essai":
            raise PromotionError(f"« {essai_name} » existe et n'a pas été créé par ce script : je n'y touche pas.")
        client.delete_registered_model(essai_name)
    uri = f"models:/{real_name}@champion"
    pipe = mlflow.sklearn.load_model(uri)
    config = dict(mlflow.models.get_model_info(uri).metadata or {})
    src = client.get_model_version_by_alias(real_name, "champion")
    mlflow.set_experiment(ESSAI_EXPERIMENT)
    with mlflow.start_run(run_name="essai_copie_du_champion"):
        mlflow.sklearn.log_model(pipe, name="model", registered_model_name=essai_name, metadata=config,
                                 skops_trusted_types=TRUSTED, pip_requirements=PIP_REQUIREMENTS)
    client.set_registered_model_tag(essai_name, "cree_par", "pipeline-essai")
    version = str(max(int(v.version) for v in client.search_model_versions(f"name='{essai_name}'")))
    for k, v in src.tags.items():
        client.set_model_version_tag(essai_name, version, k, v)
    client.set_model_version_tag(essai_name, version, "essai", "true")
    client.set_registered_model_alias(essai_name, "champion", version)


def promote(tracking_uri, run_id, verify_frame, essai=False, actor="local", github_run_id="", keep_essai=False):
    """Promeut le challenger du run `run_id`. `verify_frame` : lignes (toutes les features) pour comparer les scores."""
    import mlflow
    import mlflow.models
    import mlflow.sklearn
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    tags = dict(client.get_run(run_id).data.tags)
    if not essai:
        if tags.get("eligible") != "True":
            raise PromotionError(f"le verdict du run {run_id} n'est pas « éligible » (eligible={tags.get('eligible')!r}) : "
                                 "aucune promotion.")
        if tags.get("promu") == "True":
            raise PromotionError(f"le run {run_id} a déjà été promu (version {tags.get('version_promue')}).")
        if tags.get("reproductibilite") == "echec":
            raise PromotionError("la reproductibilité a échoué pour ce run : aucune promotion.")
    saved = mlflow.artifacts.load_dict(f"runs:/{run_id}/challenger.json")
    name = REGISTERED_NAME + (ESSAI_SUFFIX if essai else "")
    try:
        if essai:
            seed_essai(client, REGISTERED_NAME, name)
        old = client.get_model_version_by_alias(name, "champion")
        if not essai and tags.get("champion_version") != str(old.version):
            raise PromotionError(f"le champion a changé depuis la comparaison (comparé : version {tags.get('champion_version')}, "
                                 f"actuel : version {old.version}) : relancer le pipeline.")

        config = dict(mlflow.models.get_model_info(saved["model_uri"]).metadata or {})
        try:
            check_config(config)
        except ModelError as e:
            raise PromotionError(f"challenger incompatible avec l'API : {e}") from e
        run_pipe = mlflow.sklearn.load_model(saved["model_uri"])
        X = verify_frame[config["features"]]
        reference = _scores(run_pipe, config, X)
        if not np.isfinite(reference).all():
            raise PromotionError("scores non finis : aucune promotion.")

        new = mlflow.register_model(saved["model_uri"], name)
        version = str(new.version)
        log(f"Version {version} enregistrée dans « {name} » (alias champion encore sur la version {old.version}).")
        registered = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        diff = float(np.max(np.abs(_scores(registered, config, X) - reference)))
        if diff > SCORE_TOL:
            raise PromotionError(f"la version {version} rechargée donne d'autres scores (écart {diff:.2e}) : alias inchangé.")

        version_tags = {k: tags[k] for k in LINEAGE_TAGS if k in tags}
        version_tags.update({"algorithme": str(config.get("algorithme", "?")), "role": "champion", "seuil": str(config["seuil"]),
                             "score": config["score"], "run_id": run_id, "promu_par": actor, "github_run_id": github_run_id,
                             "remplace_version": str(old.version), "val_pr_auc": f"{saved['val']['pr_auc']:.4f}",
                             "essai": str(essai).lower()})
        for k, v in version_tags.items():
            client.set_model_version_tag(name, version, k, v)
        client.set_model_version_tag(name, str(old.version), "ancien_champion", "true")
        client.set_model_version_tag(name, str(old.version), "remplace_par_version", version)

        client.set_registered_model_alias(name, "champion", version)
        try:
            now = load_from_registry(tracking_uri, name, "champion")
            if now.version != version or abs(now.seuil - float(config["seuil"])) > SCORE_TOL or \
                    float(np.max(np.abs(now.score(X) - reference))) > SCORE_TOL:
                raise PromotionError("le champion rechargé par son alias n'est pas la version promue.")
        except Exception as e:  # noqa: BLE001 - quoi que ce soit : on remet l'ancien champion
            client.set_registered_model_alias(name, "champion", str(old.version))
            raise PromotionError(f"contrôle final raté ({e}) : alias « champion » REMIS sur la version {old.version}.") from e

        for k, v in {"promu": "essai" if essai else "True", "version_promue": version,
                     "remplace_version": str(old.version), "promu_par": actor}.items():
            client.set_tag(run_id, k, v)
        return {"modele": name, "version_promue": version, "ancienne_version": str(old.version), "essai": essai,
                "pr_auc_val": saved["val"]["pr_auc"], "seuil": float(config["seuil"]), "algorithme": config.get("algorithme")}
    finally:
        if essai and not keep_essai:
            try:
                if client.get_registered_model(name).tags.get("cree_par") == "pipeline-essai":
                    client.delete_registered_model(name)
                    log(f"Modèle jetable « {name} » supprimé.")
            except Exception as e:  # noqa: BLE001 - absent ou déjà supprimé
                log(f"(nettoyage du modèle jetable : {type(e).__name__})")


def render(result):
    if result["essai"]:
        return "\n".join(["## Promotion du challenger : ESSAI (modèle jetable, le vrai registre n'a pas été touché)", "",
                          f"- Modèle jetable : `{result['modele']}` (supprimé à la fin)",
                          f"- Version promue dans la répétition : {result['version_promue']} "
                          f"(ancienne : {result['ancienne_version']})", ""])
    return "\n".join(["## Promotion du challenger : PROMOTION RÉELLE", "",
                      f"- Modèle : `{result['modele']}`",
                      f"- Nouvelle version championne : **{result['version_promue']}** ({result['algorithme']}), "
                      f"PR-AUC de val {result['pr_auc_val']:.4f}, seuil {result['seuil']:+.4f}",
                      f"- Ancien champion : version {result['ancienne_version']}, étiquetée `ancien_champion` "
                      "(jamais supprimée)", "",
                      "**L'API ne relit le registre qu'au démarrage : la redémarrer pour utiliser le nouveau champion**"
                      " (`docker restart opssentinel-api`). Retour arrière : `python scripts/rollback_model.py`.", ""])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db"))
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "processed" / "dataset_v2.parquet")
    ap.add_argument("--essai", action="store_true", help="répétition sur un modèle jetable (le verdict n'est pas exigé)")
    ap.add_argument("--garder-essai", action="store_true", help="ne pas supprimer le modèle jetable à la fin")
    args = ap.parse_args(argv)

    from src.training import pipeline as pl
    frame = pl.prepare(pd.read_parquet(args.data))
    try:
        result = promote(args.tracking_uri, args.run_id, frame.X[frame.va], essai=args.essai,
                         actor=os.environ.get("GITHUB_ACTOR", "local"), github_run_id=os.environ.get("GITHUB_RUN_ID", ""),
                         keep_essai=args.garder_essai)
    except PromotionError as e:
        log(f"PROMOTION REFUSÉE : {e}")
        return 1
    report = render(result)
    log("\n" + report)
    log(json.dumps(result, ensure_ascii=False))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
