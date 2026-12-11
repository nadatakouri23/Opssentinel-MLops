"""Pipeline ML : règles de décision, reproductibilité, compatibilité API, lancement, workflow et garde-fous."""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.training import pipeline as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def summ(pr=0.90, fa=1.0, det=12, n=12):
    return {"pr_auc": pr, "fausses_alarmes_par_heure": fa, "detectes": det, "incidents": n}


def names_failed(verdict):
    return [c["nom"] for c in verdict["conditions"] if not c["ok"]]


# ----------------------------------------------------------------------------- décision
def test_un_challenger_qui_remplit_les_quatre_conditions_est_eligible():
    v = pl.decide(summ(0.898, 1.37), summ(0.91, 1.2, 11), True, "ok")
    assert v["eligible"] and v["verdict"].startswith("ELIGIBLE") and len(v["conditions"]) == 4


def test_gain_de_pr_auc_exactement_au_seuil():
    assert pl.decide(summ(0.90), summ(0.91), True)["eligible"]                       # +0,01 pile : accepté
    assert not pl.decide(summ(0.90), summ(0.9099), True)["eligible"]                 # juste en dessous : refusé
    assert "PR-AUC" in names_failed(pl.decide(summ(0.90), summ(0.9099), True))[0]


def test_fausses_alarmes_du_challenger_ne_doivent_pas_depasser_celles_du_champion():
    assert pl.decide(summ(fa=2.0), summ(0.95, 2.0), True)["eligible"]               # égalité acceptée
    v = pl.decide(summ(fa=2.0), summ(0.95, 2.01), True)
    assert not v["eligible"] and "fausses alarmes par heure <=" in names_failed(v)[0]


def test_test_de_scenario_au_moins_10_sur_12_et_au_plus_6_fausses_alarmes_par_heure():
    champ = summ(0.80, 9.0)                      # champion mauvais : les conditions 1 et 2 ne gênent pas
    assert pl.min_detected(12) == 10
    assert pl.decide(champ, summ(0.95, 6.0, 10), True)["eligible"]                   # 10/12 et 6,0 /h : accepté
    v9 = pl.decide(champ, summ(0.95, 1.0, 9), True)
    assert not v9["eligible"] and names_failed(v9)[0].startswith("test de scénario")  # 9/12 : refusé
    v7 = pl.decide(champ, summ(0.95, 6.01, 12), True)
    assert not v7["eligible"] and names_failed(v7)[0].startswith("test de scénario")  # 6,01 /h : refusé


def test_le_nombre_d_incidents_requis_suit_la_proportion():
    assert pl.min_detected(6) == 5 and pl.min_detected(24) == 20 and pl.min_detected(0) == 0


def test_un_modele_incompatible_avec_l_api_n_est_jamais_eligible():
    v = pl.decide(summ(0.80, 9.0), summ(0.99, 0.1), False, "scores non finis")
    assert not v["eligible"] and "compatible avec l'API" in names_failed(v)[0]
    assert v["conditions"][3]["detail"] == "scores non finis"


def test_les_regles_de_decision_sont_celles_validees():
    assert (pl.MIN_PR_AUC_GAIN, pl.SCENARIO_MAX_FALSE_ALARMS_H) == (0.01, 6.0)
    assert pl.SCENARIO_MIN_DETECTED == pytest.approx(10 / 12)


# ----------------------------------------------------------------------------- reproductibilité
def candidate(thr=-0.3584255175, pr=0.89817):
    return pl.Candidate(name="regression_logistique", algo="LogisticRegression", score_kind="decision_function", pipe=None,
                        params={}, thr=thr, val={"pr_auc": pr})


CHAMP = {"features": ["a", "b"], "seuil": -0.3584255175}


def test_reproductibilite_identique_acceptee():
    r = pl.check_reproducibility(candidate(), ["a", "b"], CHAMP, 0.8982, True)
    assert r["ok"] and r["applicable"]


def test_reproductibilite_seuil_pr_auc_et_features_sont_controles():
    bad_thr = pl.check_reproducibility(candidate(thr=-0.3584255175 + 1e-4), ["a", "b"], CHAMP, 0.8982, True)
    assert not bad_thr["ok"] and "seuil" in bad_thr["detail"]
    bad_ap = pl.check_reproducibility(candidate(pr=0.9005), ["a", "b"], CHAMP, 0.8982, True)
    assert not bad_ap["ok"] and "PR-AUC" in bad_ap["detail"]
    bad_f = pl.check_reproducibility(candidate(), ["a", "c"], CHAMP, 0.8982, True)
    assert not bad_f["ok"] and "features" in bad_f["detail"]
    tiny = pl.check_reproducibility(candidate(thr=-0.3584255175 + 1e-8, pr=0.89817 + 3e-5), ["a", "b"], CHAMP, 0.8982, True)
    assert tiny["ok"]                                       # sous les tolérances : accepté (arrondi du registre)


def test_reproductibilite_non_applicable_sur_un_autre_jeu_de_donnees():
    r = pl.check_reproducibility(candidate(thr=5.0, pr=0.1), ["z"], CHAMP, 0.8982, False)
    assert r["ok"] and not r["applicable"] and "non applicable" in r["detail"]


# ----------------------------------------------------------------------------- vraies données : le champion est retrouvé
DATA = ROOT / "data" / "processed" / "dataset_v2.parquet"


@pytest.mark.skipif(not DATA.exists(), reason="données absentes : lancer `dvc pull`")
def test_sur_dataset_v2_la_regression_logistique_retrouve_le_champion():
    p = pl.prepare(pd.read_parquet(DATA))
    cands = pl.train_candidates(p)
    lr = cands["regression_logistique"]
    assert lr.params["C"] == 1.0 and len(p.kept) == 63
    assert lr.thr == pytest.approx(-0.3584255175070113, abs=1e-6)
    assert lr.val["pr_auc"] == pytest.approx(0.898, abs=5e-4)
    assert pl.best_candidate(cands).val["pr_auc"] >= lr.val["pr_auc"]
    assert lr.val["detectes"] == 12 and lr.val["incidents"] == 12


# ----------------------------------------------------------------------------- compatibilité API
def test_compatibilite_api_refuse_scores_non_finis_et_seuil_different():
    import compare_models as cm
    from src.serving.model import LoadedModel

    class Pipe:
        def __init__(self, out): self.out = out
        def decision_function(self, X): return np.full(len(X), self.out)

    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    def model(out, thr=0.5):
        return LoadedModel(pipe=Pipe(out), features=["a"], seuil=thr, score_kind="decision_function", k_alarme=3,
                           algorithme="LogisticRegression")
    assert cm.api_compatibility(model(1.0), X, {"seuil": 0.5})[0] is True
    assert cm.api_compatibility(model(np.nan), X, {"seuil": 0.5})[0] is False
    ok, detail = cm.api_compatibility(model(1.0, 0.6), X, {"seuil": 0.5})
    assert not ok and "seuil" in detail


# ----------------------------------------------------------------------------- lancement par `gh`
def test_le_lanceur_ne_lance_rien_sans_confirmation(tmp_path):
    import lancer_pipeline_ml as lp
    calls = []
    run = lambda cmd, **k: calls.append(cmd) or type("R", (), {"returncode": 0})()
    assert lp.main([], ask=lambda _: "non", run=run, which=lambda _: "gh") == 1 and calls == []
    assert lp.main([], ask=lambda _: "", run=run, which=lambda _: "gh") == 1 and calls == []
    assert lp.main(["--raison", "test"], ask=lambda _: "oui", run=run, which=lambda _: "gh") == 0
    assert calls == [["gh", "workflow", "run", "pipeline-ml.yml", "--ref", "main", "-f", "raison=test"]]


def test_le_lanceur_signale_gh_absent_sans_rien_lancer():
    import lancer_pipeline_ml as lp
    calls = []
    assert lp.main([], ask=lambda _: "oui", run=lambda *a, **k: calls.append(a), which=lambda _: None) == 2 and calls == []


def test_le_lanceur_lit_la_recommandation_de_derive(tmp_path, monkeypatch, capsys):
    import lancer_pipeline_ml as lp
    f = tmp_path / "reco.json"; f.write_text(json.dumps({"derive_detectee": True, "recommandation": "Dérive détectée"}), encoding="utf-8")
    monkeypatch.setattr(lp, "RECOMMENDATION", f)
    calls = []
    run = lambda cmd, **k: calls.append(cmd) or type("R", (), {"returncode": 0})()
    assert lp.main([], ask=lambda _: "oui", run=run, which=lambda _: "gh") == 0
    assert calls[0][-1] == "raison=derive detectee" and "Dérive détectée" in capsys.readouterr().out
    assert lp.read_recommendation(tmp_path / "absent.json") is None


# ----------------------------------------------------------------------------- workflow
WORKFLOW = ROOT / ".github" / "workflows" / "pipeline-ml.yml"


def wf():
    doc = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    doc["on"] = doc.pop(True, doc.get("on"))
    return doc


def code_lines(path):
    return "\n".join(l for l in path.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#"))


def test_le_workflow_se_lance_a_la_main_seulement_depuis_main():
    doc = wf()
    assert list(doc["on"]) == ["workflow_dispatch"]
    assert doc["jobs"]["donnees"]["if"] == "github.ref == 'refs/heads/main'"
    assert doc["jobs"]["entrainement"]["needs"] == "donnees" and doc["jobs"]["comparaison"]["needs"] == "entrainement"
    assert doc["permissions"] == {"contents": "read"} and doc["concurrency"]["cancel-in-progress"] is False


def test_les_secrets_sont_limites_aux_deux_secrets_dagshub_et_jamais_ecrits_dans_un_fichier():
    text = code_lines(WORKFLOW)
    assert set(re.findall(r"secrets\.\w+", text)) == {"secrets.DAGSHUB_USERNAME", "secrets.DAGSHUB_TOKEN"}
    for line in text.splitlines():
        if "secrets." in line:
            assert line.strip().startswith(("DAGSHUB_", "MLFLOW_TRACKING_")), line      # seulement dans `env:` d'une étape
    run_blocks = "\n".join(str(s.get("run", "")) for j in wf()["jobs"].values() for s in j["steps"])
    assert "secrets." not in run_blocks and "echo $DAGSHUB" not in run_blocks
    assert "dvc remote modify --local" in run_blocks and "dvc remote modify origin" not in run_blocks
    assert ">>" not in run_blocks.replace("$GITHUB_OUTPUT", "")


def test_le_dvc_pull_est_limite_au_jeu_d_entrainement():
    pulls = [l.strip() for l in code_lines(WORKFLOW).splitlines() if l.strip().startswith("dvc pull")]
    assert pulls == ["dvc pull data/processed/dataset_v2.parquet data/processed/dataset_v2.manifest.json"]
    text = code_lines(WORKFLOW)
    for forbidden in ("data/raw", "dataset_v3", "test_externe", "--external", "demo", "--final"):
        assert forbidden not in text, forbidden


def test_le_test_du_manifeste_tourne_vraiment_et_un_test_saute_fait_echouer():
    run = next(s["run"] for s in wf()["jobs"]["donnees"]["steps"] if "-m pytest" in str(s.get("run", "")))
    assert "test_colonnes_attendues_egales_a_celles_du_dataset" in run and "-rs" in run
    assert "grep -q SKIPPED" in run and "exit 1" in run


def test_les_trois_premiers_jobs_ne_promeuvent_rien_et_n_ont_pas_d_environnement_de_production():
    """Seul le job 4 « promotion » (voir tests/test_promotion.py) a l'environnement de production et écrit dans le registre."""
    jobs = wf()["jobs"]
    for name in ("donnees", "entrainement", "comparaison"):
        text = yaml.safe_dump(jobs[name]).lower()
        assert "environment" not in jobs[name] and "production" not in text, name
        for forbidden in ("alias", "register", "promot", "rollback"):
            assert forbidden not in text.replace("promotion_", "").replace("essai_promotion", ""), (name, forbidden)


def test_validation_avant_entrainement_et_les_dependances_sont_figees():
    steps = [str(s.get("run", "")) for s in wf()["jobs"]["donnees"]["steps"]]
    assert next(i for i, s in enumerate(steps) if "validate_data.py" in s) > next(i for i, s in enumerate(steps) if "dvc pull" in s)
    for line in (ROOT / "requirements-pipeline.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith(("#", "-r")):
            assert "==" in line, line
    assert "dvc==3.67.1" in (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- aucun accès interdit, aucune promotion
def code_only(name):
    tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body.pop(0)
            node.body = node.body or [ast.Pass()]
    return ast.unparse(tree).lower()


PIPELINE_CODE = ("src/training/pipeline.py", "scripts/train_challenger.py", "scripts/compare_models.py", "scripts/lancer_pipeline_ml.py")


@pytest.mark.parametrize("name", PIPELINE_CODE)
def test_aucun_acces_au_jeu_externe_aux_demos_ni_au_test(name):
    code = code_only(name)
    for forbidden in ("test_externe", "--external", "dataset_v3", "data/demo", "demo-", "--final", '"test"'):
        assert forbidden not in code, (name, forbidden)


@pytest.mark.parametrize("name", PIPELINE_CODE)
def test_aucune_promotion_ni_ecriture_dans_le_registre(name):
    code = code_only(name)
    for forbidden in ("set_registered_model_alias", "registered_model_name", "register_model", "set_model_version_tag",
                      "transition_model_version", "delete_model", "token", "password"):
        assert forbidden not in code, (name, forbidden)


def test_le_pipeline_n_entraine_que_sur_train_et_ne_choisit_que_sur_val():
    code = code_only("src/training/pipeline.py")
    assert "te" not in re.findall(r"\bp\.te\b", code) and "split == 'test'" not in code


def test_le_lanceur_transmet_l_option_d_essai_de_promotion_seulement_si_demandee():
    import lancer_pipeline_ml as lp
    calls = []
    run = lambda cmd, **k: calls.append(cmd) or type("R", (), {"returncode": 0})()
    assert lp.main(["--essai-promotion"], ask=lambda _: "oui", run=run, which=lambda _: "gh") == 0
    assert calls[0][-2:] == ["-f", "essai_promotion=true"]
    assert lp.main([], ask=lambda _: "oui", run=run, which=lambda _: "gh") == 0
    assert "essai_promotion=true" not in calls[1]
