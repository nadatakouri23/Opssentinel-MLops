"""Garde-fous sur les workflows GitHub Actions : le contrôle qualité doit réellement bloquer, et rester sans risque.

Ces tests lisent seulement les fichiers de .github/workflows ; ils ne lancent rien.
"""
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
FILES = sorted(WORKFLOWS.glob("*.yml"))


def load(path):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["on"] = doc.pop(True, doc.get("on"))        # YAML lit la clé `on` comme le booléen True
    return doc


def steps_text(job):
    return "\n".join(str(s.get("run", "")) + " " + str(s.get("uses", "")) for s in job["steps"])


def test_il_y_a_au_moins_le_workflow_ci():
    assert (WORKFLOWS / "ci.yml").exists()


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_aucune_etape_ne_peut_echouer_sans_bloquer(path):
    text = path.read_text(encoding="utf-8")
    assert "continue-on-error" not in text, "un échec ne doit jamais être ignoré"
    assert "|| true" not in text and "|| exit 0" not in text


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_test_externe_jamais_utilise(path):
    text = path.read_text(encoding="utf-8")
    assert "--external" not in text and "test_externe" not in text and "dataset_v3" not in text


def test_ci_se_declenche_sur_push_et_pull_request_sans_secret():
    ci = load(WORKFLOWS / "ci.yml")
    assert {"push", "pull_request"} <= set(ci["on"])
    assert "secrets." not in (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert ci["permissions"] == {"contents": "read"}


def test_ci_lance_les_tests_rapides_et_construit_l_image():
    jobs = load(WORKFLOWS / "ci.yml")["jobs"]
    assert 'pytest -m "not slow"' in steps_text(jobs["tests"])
    assert "requirements-dev.txt" in steps_text(jobs["tests"])
    docker = steps_text(jobs["docker"])
    assert "build-push-action" in docker and "smoke_test_api_image.py" in docker
    assert any(s.get("with", {}).get("file") == "docker/api/Dockerfile" for s in jobs["docker"]["steps"])
