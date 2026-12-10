"""Le tableau de bord Grafana et les règles d'alerte ne doivent parler que de métriques que l'API expose vraiment.

Si une métrique est renommée côté API, ces tests échouent au lieu de laisser un panneau vide en silence.
"""
import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from src.serving.app import create_app
from src.serving.settings import Settings

MON = Path(__file__).resolve().parent.parent / "docker" / "monitoring"
DASHBOARD = MON / "grafana" / "dashboards" / "opssentinel-modele.json"
ALERTS = MON / "grafana" / "provisioning" / "alerting" / "opssentinel-modele.yml"
PROM_CONFIG = MON / "prometheus" / "prometheus.yml"


@pytest.fixture(scope="module")
def exposed():
    """Noms de toutes les séries que l'API peut exposer (familles + suffixes des histogrammes)."""
    with TestClient(create_app(Settings(), loader=lambda: (_ for _ in ()).throw(__import__("src.serving.model", fromlist=["x"]).ModelError("x")))) as c:
        text = c.get("/metrics").text
    families = set(re.findall(r"^# HELP (opssentinel_\w+) ", text, re.M))
    names = set(families)
    for f in families:
        names |= {f + s for s in ("_bucket", "_count", "_sum", "_created")}
    assert "opssentinel_predictions_total" in names and "opssentinel_predict_duration_seconds_bucket" in names
    return names


def metrics_in(expr):
    return set(re.findall(r"\bopssentinel_[a-z_]+\b", expr))


def dashboard():
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def exprs(doc):
    return [(p["title"], t["expr"]) for p in doc["panels"] for t in p.get("targets", [])]


def test_tableau_de_bord_identite_et_rafraichissement():
    d = dashboard()
    assert d["uid"] == "opssentinel-modele" and d["title"] == "OpsSentinel - Modèle"
    assert d["refresh"] and "opssentinel" in d["tags"]


def test_tableau_de_bord_couvre_ce_qui_est_demande():
    titles = " | ".join(p["title"] for p in dashboard()["panels"]).lower()
    for needed in ("score", "seuil", "alarme", "statut", "durée", "modèle en service", "image en service", "api"):
        assert needed in titles, needed


def test_chaque_panneau_a_une_description_la_source_prometheus_et_une_requete():
    for p in dashboard()["panels"]:
        assert p.get("description"), f"{p['title']} : pas de description"
        assert p["datasource"]["uid"] == "prometheus"
        assert p["targets"] and all(t["expr"].strip() for t in p["targets"])
        assert all(t["datasource"]["uid"] == "prometheus" for t in p["targets"])


def test_panneaux_dans_la_grille_sans_chevauchement():
    panels = dashboard()["panels"]
    assert len({p["id"] for p in panels}) == len(panels)
    for p in panels:
        g = p["gridPos"]
        assert 0 <= g["x"] and g["x"] + g["w"] <= 24 and g["w"] > 0 and g["h"] > 0
    for i, a in enumerate(panels):
        for b in panels[i + 1:]:
            ga, gb = a["gridPos"], b["gridPos"]
            overlap = ga["x"] < gb["x"] + gb["w"] and gb["x"] < ga["x"] + ga["w"] and ga["y"] < gb["y"] + gb["h"] and gb["y"] < ga["y"] + ga["h"]
            assert not overlap, f"{a['title']} chevauche {b['title']}"


def test_le_tableau_de_bord_n_utilise_que_des_metriques_exposees_par_l_api(exposed):
    for title, expr in exprs(dashboard()):
        unknown = metrics_in(expr) - exposed
        assert not unknown, f"{title} : métrique inconnue {unknown}"


def test_le_job_prometheus_utilise_existe():
    jobs = {j["job_name"] for j in yaml.safe_load(PROM_CONFIG.read_text(encoding="utf-8"))["scrape_configs"]}
    used = set(re.findall(r'job="([^"]+)"', " ".join(e for _, e in exprs(dashboard()))))
    used |= set(re.findall(r'job="([^"]+)"', ALERTS.read_text(encoding="utf-8")))
    assert used and used <= jobs, f"jobs utilisés {used}, jobs configurés {jobs}"


# ----------------------------------------------------------------------------- règles d'alerte
def rules():
    return yaml.safe_load(ALERTS.read_text(encoding="utf-8"))["groups"][0]["rules"]


def test_trois_regles_d_alerte_attendues():
    titles = {r["title"] for r in rules()}
    assert titles == {"API indisponible", "Alarme active", "Trop de trous de mesure"}
    assert len({r["uid"] for r in rules()}) == 3


def test_regles_bien_formees_et_sur_des_metriques_exposees(exposed):
    for r in rules():
        refs = {d["refId"]: d for d in r["data"]}
        assert r["condition"] in refs and set(refs) == {"A", "B", "C"}
        assert refs["A"]["datasourceUid"] == "prometheus" and refs["B"]["model"]["expression"] == "A"
        assert refs["C"]["model"]["expression"] == "B" and refs["C"]["model"]["type"] == "threshold"
        assert not (metrics_in(refs["A"]["model"]["expr"]) - exposed), r["title"]
        assert r["labels"]["severity"] in ("critical", "warning") and r["annotations"]["summary"] and r["annotations"]["description"]
        assert re.fullmatch(r"\d+[sm]", r["for"])


def test_api_indisponible_alerte_aussi_quand_la_cible_disparait():
    r = next(r for r in rules() if r["title"] == "API indisponible")
    assert r["noDataState"] == "Alerting" and r["for"] == "1m" and r["labels"]["severity"] == "critical"
