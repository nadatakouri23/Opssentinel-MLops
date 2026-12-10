"""Hygiène des secrets : aucun jeton ne doit pouvoir se retrouver dans le dépôt par accident."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MONITORING = ROOT / "docker" / "monitoring"


def test_le_fichier_env_est_ignore_par_git_et_par_docker():
    assert ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert ".env" in (ROOT / ".dockerignore").read_text(encoding="utf-8").split()


def test_le_modele_d_env_ne_contient_qu_un_texte_a_remplacer():
    lines = (MONITORING / ".env.example").read_text(encoding="utf-8").splitlines()
    values = dict(l.split("=", 1) for l in lines if l and not l.startswith("#"))
    assert values["MLFLOW_TRACKING_PASSWORD"] == "remplacer-par-le-jeton"


def test_compose_lit_le_jeton_dans_l_environnement_sans_le_contenir():
    for name in ("docker-compose.yml", "docker-compose.registre-local.yml"):
        text = (MONITORING / name).read_text(encoding="utf-8")
        env = yaml.safe_load(text)["services"]["api"]["environment"]
        assert str(env.get("MLFLOW_TRACKING_PASSWORD", "${x}")).startswith("${"), name
    assert "MLFLOW_TRACKING_PASSWORD" in (MONITORING / "docker-compose.yml").read_text(encoding="utf-8")


def test_le_mode_hors_ligne_monte_le_registre_en_lecture_seule():
    spec = yaml.safe_load((MONITORING / "docker-compose.registre-local.yml").read_text(encoding="utf-8"))
    api = spec["services"]["api"]
    assert api["environment"]["OPSSENTINEL_TRACKING_URI"] == "sqlite:////mlruns/mlflow.db"
    assert api["volumes"] == ["../../deploy/registry:/mlruns:ro"]
    assert "volumes" not in yaml.safe_load((MONITORING / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["api"]
