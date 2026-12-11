"""Promotion du champion et retour arrière : chaque garde-fou doit RÉELLEMENT refuser quand la règle est violée.

Les tests utilisent un registre MLflow jetable (base SQLite dans un dossier temporaire) avec de petits modèles synthétiques :
ni DagsHub, ni les vraies données, ni le vrai registre.
"""
import ast
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import promote_model as pm      # noqa: E402
import rollback_model as rb     # noqa: E402

mlflow = pytest.importorskip("mlflow")
from mlflow import MlflowClient                     # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline                # noqa: E402
from sklearn.preprocessing import StandardScaler     # noqa: E402

from src.serving.model import ModelError, live_feature_names  # noqa: E402

NAME = pm.REGISTERED_NAME
FEATURES = live_feature_names()[:3]


def fitted(seed, coef_scale=1.0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=FEATURES)
    y = (X.iloc[:, 0] * coef_scale + rng.normal(scale=0.5, size=120) > 0).astype(int)
    return Pipeline([("normalisation", StandardScaler()), ("modele", LogisticRegression(max_iter=500))]).fit(X, y), X


def config(features=None, seuil=0.1):
    return {"features": list(features or FEATURES), "seuil": seuil, "score": "decision_function", "alarme_k_lignes": 3,
            "pas_s": 5, "algorithme": "LogisticRegression", "parametres": {}}


FAST = ["scikit-learn"]      # sans cela, MLflow déduit les dépendances du modèle en relançant Python (30 s par modèle)


@pytest.fixture(scope="module")
def base_registry(tmp_path_factory):
    """Construit UNE fois (c'est lent) un registre jetable : un champion (version 1) et un run de challenger éligible."""
    d = tmp_path_factory.mktemp("registre")
    mlflow.set_tracking_uri(f"sqlite:///{d.as_posix()}/m.db")
    client = MlflowClient()
    exp = client.create_experiment("e", artifact_location=(d / "art").as_posix())
    champion, X = fitted(1)
    with mlflow.start_run(experiment_id=exp):
        mlflow.sklearn.log_model(champion, name="model", registered_model_name=NAME, metadata=config(seuil=0.1),
                                 pip_requirements=FAST)
    client.set_registered_model_alias(NAME, "champion", "1")
    for k, v in {"val_pr_auc": "0.8982", "dataset_sha256": "abc", "git_commit": "c0ffee"}.items():
        client.set_model_version_tag(NAME, "1", k, v)
    challenger, _ = fitted(2, coef_scale=2.0)
    with mlflow.start_run(experiment_id=exp) as run:
        info = mlflow.sklearn.log_model(challenger, name="model", metadata=config(seuil=0.3), pip_requirements=FAST)
        mlflow.log_dict({"run_id": run.info.run_id, "model_uri": info.model_uri, "seuil": 0.3,
                         "val": {"pr_auc": 0.91}}, "challenger.json")
        mlflow.set_tags({"eligible": "True", "champion_version": "1", "promu": "False", "reproductibilite": "ok",
                         "git_commit": "deadbeef", "dataset_sha256": "abc", "dataset": "dataset_v2"})
    return d, run.info.run_id, X


@pytest.fixture
def registry(base_registry, tmp_path, monkeypatch):
    """Une COPIE de la base du registre pour chaque test (les fichiers de modèles, lus seulement, sont partagés)."""
    d, run_id, X = base_registry
    shutil.copy(d / "m.db", tmp_path / "m.db")
    uri = f"sqlite:///{tmp_path.as_posix()}/m.db"
    mlflow.set_tracking_uri(uri)
    monkeypatch.setattr(pm, "PIP_REQUIREMENTS", FAST)
    return uri, run_id, MlflowClient(), X


def alias(client, name, a="champion"):
    return str(client.get_model_version_by_alias(name, a).version)


# ----------------------------------------------------------------------------- promotion réelle
def test_la_promotion_deplace_l_alias_etiquette_l_ancien_et_trace_le_run(registry):
    uri, run_id, client, X = registry
    r = pm.promote(uri, run_id, X, actor="nada", github_run_id="42")
    assert r["version_promue"] == "2" and r["ancienne_version"] == "1" and r["essai"] is False
    assert alias(client, NAME) == "2"
    old = client.get_model_version(NAME, "1").tags
    assert old["ancien_champion"] == "true" and old["remplace_par_version"] == "2"
    new = client.get_model_version(NAME, "2").tags
    assert new["role"] == "champion" and new["remplace_version"] == "1" and new["promu_par"] == "nada"
    assert new["val_pr_auc"] == "0.9100" and new["git_commit"] == "deadbeef" and new["essai"] == "false"
    assert len(client.search_model_versions(f"name='{NAME}'")) == 2, "aucune version supprimée"
    tags = client.get_run(run_id).data.tags
    assert tags["promu"] == "True" and tags["version_promue"] == "2"
    from src.serving.model import load_from_registry
    loaded = load_from_registry(uri, NAME, "champion")
    assert loaded.version == "2" and loaded.seuil == pytest.approx(0.3)


@pytest.mark.parametrize("tag,value,fragment", [("eligible", "False", "éligible"), ("promu", "True", "déjà été promu"),
                                                ("reproductibilite", "echec", "reproductibilité"),
                                                ("champion_version", "7", "champion a changé")])
def test_la_promotion_refuse_un_run_non_eligible_deja_promu_ou_perime(registry, tag, value, fragment):
    uri, run_id, client, X = registry
    client.set_tag(run_id, tag, value)
    with pytest.raises(pm.PromotionError, match=fragment):
        pm.promote(uri, run_id, X)
    assert alias(client, NAME) == "1" and len(client.search_model_versions(f"name='{NAME}'")) == 1


def test_un_challenger_incompatible_avec_l_api_est_refuse(registry, tmp_path):
    uri, run_id, client, X = registry
    bad, _ = fitted(3)
    exp = client.get_experiment_by_name("e").experiment_id
    with mlflow.start_run(experiment_id=exp) as run:
        info = mlflow.sklearn.log_model(bad, name="model", metadata=config(features=["feature_inconnue"]), pip_requirements=FAST)
        mlflow.log_dict({"model_uri": info.model_uri, "val": {"pr_auc": 0.9}}, "challenger.json")
        mlflow.set_tags({"eligible": "True", "champion_version": "1"})
    with pytest.raises(pm.PromotionError, match="incompatible avec l'API"):
        pm.promote(uri, run.info.run_id, X)
    assert alias(client, NAME) == "1"


def test_des_scores_differents_apres_enregistrement_laissent_l_alias_en_place(registry, monkeypatch):
    uri, run_id, client, X = registry
    real = pm._scores
    calls = []

    def drifting(pipe, cfg, frame):
        calls.append(1)
        return real(pipe, cfg, frame) + (0.5 if len(calls) == 2 else 0.0)
    monkeypatch.setattr(pm, "_scores", drifting)
    with pytest.raises(pm.PromotionError, match="d'autres scores"):
        pm.promote(uri, run_id, X)
    assert alias(client, NAME) == "1"
    assert "ancien_champion" not in client.get_model_version(NAME, "1").tags


def test_un_controle_final_rate_remet_l_ancien_champion(registry, monkeypatch):
    uri, run_id, client, X = registry

    def broken(*a, **k):
        raise ModelError("chargement impossible")
    monkeypatch.setattr(pm, "load_from_registry", broken)
    with pytest.raises(pm.PromotionError, match="REMIS sur la version 1"):
        pm.promote(uri, run_id, X)
    assert alias(client, NAME) == "1"


# ----------------------------------------------------------------------------- répétition sur un modèle jetable
def test_l_essai_ne_touche_pas_au_vrai_registre_et_supprime_le_modele_jetable(registry):
    uri, run_id, client, X = registry
    client.set_tag(run_id, "eligible", "False")                      # l'essai n'exige pas le verdict
    r = pm.promote(uri, run_id, X, essai=True)
    assert r["essai"] is True and r["modele"] == NAME + pm.ESSAI_SUFFIX
    assert alias(client, NAME) == "1" and len(client.search_model_versions(f"name='{NAME}'")) == 1
    assert client.get_run(run_id).data.tags["promu"] == "essai"
    assert [m.name for m in client.search_registered_models()] == [NAME], "le modèle jetable est supprimé"


def test_l_essai_garde_le_modele_jetable_sur_demande_avec_son_etiquette(registry):
    uri, run_id, client, X = registry
    pm.promote(uri, run_id, X, essai=True, keep_essai=True)
    essai = client.get_registered_model(NAME + pm.ESSAI_SUFFIX)
    assert essai.tags["cree_par"] == "pipeline-essai" and alias(client, essai.name) == "2"
    assert client.get_model_version(essai.name, "2").tags["essai"] == "true"


def test_l_essai_ne_touche_pas_a_un_modele_du_meme_nom_qu_il_n_a_pas_cree(registry):
    uri, run_id, client, X = registry
    client.create_registered_model(NAME + pm.ESSAI_SUFFIX)
    with pytest.raises(pm.PromotionError, match="n'a pas été créé par ce script"):
        pm.promote(uri, run_id, X, essai=True)
    assert client.get_registered_model(NAME + pm.ESSAI_SUFFIX).name       # toujours là
    assert alias(client, NAME) == "1"


# ----------------------------------------------------------------------------- retour arrière
def test_le_retour_arriere_remet_l_ancien_champion_sans_rien_supprimer(registry):
    uri, run_id, client, X = registry
    with pytest.raises(ValueError, match="aucune version"):
        rb.find_previous(client, NAME)                                 # rien à restaurer avant une promotion
    pm.promote(uri, run_id, X)
    current, previous = rb.find_previous(client, NAME)
    assert (str(current.version), str(previous.version)) == ("2", "1")
    assert rb.rollback(client, NAME, ask=lambda _: "non") is None and alias(client, NAME) == "2"
    assert rb.rollback(client, NAME, dry_run=True) is None and alias(client, NAME) == "2"
    assert rb.rollback(client, NAME, ask=lambda _: "oui") == "1" and alias(client, NAME) == "1"
    assert client.get_model_version(NAME, "2").tags["retire"] == "true"
    assert len(client.search_model_versions(f"name='{NAME}'")) == 2


# ----------------------------------------------------------------------------- workflow, garde-fous du code
WORKFLOW = ROOT / ".github" / "workflows" / "pipeline-ml.yml"


def test_le_job_de_promotion_attend_une_approbation_et_le_verdict():
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    job = doc["jobs"]["promotion"]
    assert job["environment"] == "production"
    assert job["needs"] == ["entrainement", "comparaison"]
    assert "needs.comparaison.outputs.eligible == 'true'" in job["if"] and "inputs.essai_promotion" in job["if"]
    assert doc[True]["workflow_dispatch"]["inputs"]["essai_promotion"]["default"] is False
    assert doc["jobs"]["donnees"]["if"] == "github.ref == 'refs/heads/main'"
    for name in ("donnees", "entrainement", "comparaison"):
        assert "environment" not in doc["jobs"][name]
        runs = " ".join(str(s.get("run", "")) for s in doc["jobs"][name]["steps"])
        assert "promote_model" not in runs and "rollback_model" not in runs, name
    promo_run = " ".join(str(s.get("run", "")) for s in job["steps"])
    assert 'promote_model.py --run-id "$RUN_ID"' in promo_run and "secrets." not in promo_run


def code_only(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body.pop(0)
            node.body = node.body or [ast.Pass()]
    return ast.unparse(tree)


def test_seuls_les_scripts_autorises_deplacent_un_alias_ou_suppriment_un_modele():
    movers, deleters = set(), set()
    for folder in ("scripts", "src"):
        for path in (ROOT / folder).rglob("*.py"):
            code = code_only(path.relative_to(ROOT).as_posix())
            if "set_registered_model_alias" in code:
                movers.add(path.name)
            if "delete_registered_model" in code or "delete_model_version" in code:
                deleters.add(path.name)
    assert movers == {"check_dagshub_mlflow.py", "migrate_registry_to_dagshub.py", "register_models.py",
                      "promote_model.py", "rollback_model.py"}
    assert deleters == {"check_dagshub_mlflow.py", "promote_model.py"}


def test_la_promotion_ne_supprime_jamais_une_version_ni_un_modele_qu_elle_n_a_pas_cree():
    code = code_only("scripts/promote_model.py")
    assert "delete_model_version" not in code and code.count("delete_registered_model") == 2
    assert "cree_par" in code and "pipeline-essai" in code
    assert "delete_" not in code_only("scripts/rollback_model.py")
    for forbidden in ("test_externe", "--external", "dataset_v3", "demo-", "token", "password"):
        assert forbidden not in code.lower(), forbidden
