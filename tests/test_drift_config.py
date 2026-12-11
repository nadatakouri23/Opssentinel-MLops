"""Configuration du service de dérive : image sans privilèges, profil Compose, dossier lié (pas de volume), versions épinglées, CI."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (ROOT / "docker" / "drift" / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = yaml.safe_load((ROOT / "docker" / "monitoring" / "docker-compose.yml").read_text(encoding="utf-8"))
CI = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))


def test_image_epinglee_sans_privileges_et_avec_sante():
    assert re.search(r"^FROM python:3\.12\.\d+-slim-bookworm AS builder", DOCKERFILE, re.M)
    assert "USER app" in DOCKERFILE and "useradd" in DOCKERFILE and "HEALTHCHECK" in DOCKERFILE
    assert "requirements-drift.txt" in DOCKERFILE and "requirements.txt" not in DOCKERFILE.replace("requirements-drift.txt", "")
    assert 'CMD ["python", "-m", "src.monitoring.drift_service"]' in DOCKERFILE
    assert (ROOT / "src" / "monitoring" / "drift_service.py").exists()
    assert "COPY src ./src" in DOCKERFILE and "data" not in re.findall(r"^COPY .*", DOCKERFILE, re.M)[-1]


def test_service_compose_en_profil_optionnel_avec_dossier_lie_et_sans_nouveau_volume():
    svc = COMPOSE["services"]["drift"]
    assert svc["profiles"] == ["drift"], "ne démarre pas avec un simple `up -d`"
    assert svc["volumes"] == ["../../reports/drift:/reports"], "dossier du dépôt (ignoré par Git), pas un volume Docker"
    assert set(COMPOSE.get("volumes", {})) == {"prometheus_data", "grafana_data"}, "aucun volume ajouté ni retiré"
    env = svc["environment"]
    assert env["INTERVAL_S"] == "900" and env["PROMETHEUS_URL"] == "http://prometheus:9090" and env["API_URL"] == "http://api:8000"
    assert not any(re.search(r"TOKEN|PASSWORD|SECRET", k) for k in env), "aucun secret"
    assert "ports" not in svc, "les métriques ne sont lues que par Prometheus, dans le réseau Docker"


def test_dependances_de_derive_toutes_epinglees_avec_pandas_2():
    lines = [l.strip() for l in (ROOT / "requirements-drift.txt").read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.\-]+==[\w.+!]+", l) for l in lines), [l for l in lines if "==" not in l]
    pins = {l.split("==")[0].lower().replace("_", "-"): l.split("==")[1] for l in lines}
    assert pins["evidently"] == "0.7.23" and pins["pandas"].startswith("2."), "Evidently ne s'importe pas avec pandas 3"
    assert "mlflow" not in pins and "fastapi" not in pins, "pas d'API ni de registre dans l'image de dérive"


def test_ci_a_un_job_derive_avec_l_environnement_de_derive_et_sans_secret():
    job = CI["jobs"]["derive"]
    text = " ".join(str(s.get("run", "")) + str(s.get("with", "")) for s in job["steps"])
    assert "requirements-drift.txt" in text and "tests/test_drift_evidently.py" in text and "tests/test_features_golden.py" in text
    assert "secrets." not in str(job) and "continue-on-error" not in str(job)


def test_dossier_des_rapports_ignore_par_git():
    assert "reports/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_les_rapports_ne_sont_jamais_envoyes_dans_le_contexte_de_construction_docker():
    assert "reports" in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
