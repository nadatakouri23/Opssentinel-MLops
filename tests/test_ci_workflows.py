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


# ----------------------------------------------------------------------------- CD : publication de l'image sur GHCR
CD = WORKFLOWS / "cd.yml"


def code_lines(path):
    """Le fichier sans les lignes de commentaire (les commentaires peuvent citer des mots interdits)."""
    return "\n".join(l for l in path.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#"))


def test_cd_se_declenche_seulement_apres_un_ci_reussi_sur_main():
    doc = load(CD)
    assert set(doc["on"]) == {"workflow_run"}, "ni push, ni déclenchement manuel : seulement après le CI"
    run = doc["on"]["workflow_run"]
    assert run["workflows"] == [load(WORKFLOWS / "ci.yml")["name"]] == ["CI"]
    assert run["types"] == ["completed"] and run["branches"] == ["main"]
    cond = doc["jobs"]["publier"]["if"]
    for needle in ("conclusion == 'success'", "event == 'push'", "head_branch == 'main'",
                   "head_repository.full_name == github.repository"):
        assert needle in cond, needle


def test_cd_permissions_minimales():
    doc = load(CD)
    assert doc["permissions"] == {"contents": "read", "packages": "write"}
    assert all("permissions" not in job for job in doc["jobs"].values()), "pas de droits élargis au niveau d'un job"


def test_cd_aucun_secret_du_projet_ni_dans_le_workflow_ni_dans_l_image():
    text = code_lines(CD)
    assert set(__import__("re").findall(r"secrets\.\w+", text)) == {"secrets.GITHUB_TOKEN"}
    for forbidden in ("DAGSHUB", "MLFLOW", "TRACKING_URI"):      # le seul « password » permis est celui de la connexion GHCR (GITHUB_TOKEN)
        assert forbidden not in text.upper(), forbidden
    dockerfile = (WORKFLOWS.parent.parent / "docker" / "api" / "Dockerfile").read_text(encoding="utf-8").upper()
    assert "PASSWORD" not in dockerfile and "TOKEN" not in dockerfile


def test_cd_publie_le_commit_valide_par_le_ci_apres_l_avoir_teste():
    doc, text = load(CD), code_lines(CD)
    assert "github.sha" not in text, "il faut le commit du CI (head_sha), pas le dernier commit de main"
    steps = doc["jobs"]["publier"]["steps"]
    assert steps[0]["with"]["ref"] == "${{ github.event.workflow_run.head_sha }}"
    assert doc["env"]["IMAGE"] == "ghcr.io/nadatakouri23/opssentinel-api"

    def index(fragment):
        return next(i for i, s in enumerate(steps) if fragment in str(s.get("run", "")) + str(s.get("uses", "")))

    build, smoke, login, publish = index("build-push-action"), index("smoke_test_api_image.py"), index("login-action"), index("docker push")
    assert build < smoke < login < publish, "construire, tester, se connecter, publier : dans cet ordre"
    assert steps[build]["with"]["push"] is False and steps[build]["with"]["load"] is True
    assert steps[build]["with"]["file"] == "docker/api/Dockerfile"
    push = steps[publish]["run"]
    assert '"$IMAGE:$SHA"' in push and '"$IMAGE:latest"' in push
    assert push.index("docker tag") > push.index('if [ "${{ steps.etiquettes.outputs.latest }}" = "oui" ]'), "latest seulement sous condition"
    assert "ls-remote" in str(steps[index("ls-remote")]["run"]) and "refs/heads/main" in str(steps[index("ls-remote")]["run"])
    assert doc["concurrency"]["cancel-in-progress"] is False
    assert "GIT_SHA=${{ env.SHA }}" in steps[build]["with"]["build-args"], "la version de l'image doit être le commit publié"


def test_compose_utilise_l_image_publiee_et_la_construction_locale_est_a_part():
    mon = WORKFLOWS.parent.parent / "docker" / "monitoring"
    api = yaml.safe_load((mon / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["api"]
    assert api["image"] == "ghcr.io/nadatakouri23/opssentinel-api:${OPSSENTINEL_API_TAG:-latest}"
    assert "build" not in api
    local = yaml.safe_load((mon / "docker-compose.build-local.yml").read_text(encoding="utf-8"))["services"]["api"]
    assert local["build"]["dockerfile"] == "docker/api/Dockerfile" and local["image"] == "opssentinel-api:local"
