"""Tests de l'API : le score donné par l'API doit être celui du modèle sur les features de l'entraînement.

Prometheus est remplacé par le faux serveur de tests/test_live_features.py (aucun Docker). Les modèles de test sont
des modèles factices entraînés sur des données synthétiques : ils servent à vérifier la TUYAUTERIE (identité du calcul,
règle d'alarme, erreurs), pas la qualité de la détection.
"""
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features.baseline_features import build_features
from src.features.live import RAW_COLUMNS, WINDOW_ROWS, recent_features, window_features
from src.serving.app import create_app, predict
from src.serving.model import LoadedModel, ModelError, check_config
from src.serving.settings import Settings
from test_live_features import FakePrometheus, make_frame

TOL = 1e-9
K = 3


@pytest.fixture(scope="module")
def world():
    """Un faux Prometheus + un vrai petit modèle entraîné sur les features de ces mêmes données."""
    df = make_frame()
    df["epoch"] -= 100_000_000           # dans le passé (l'API refuse un instant futur) ; multiple de 5 s
    offline, _ = build_features(df)
    kept = list(offline.columns)[:20]
    X = offline[kept].fillna(0.0)
    y = (X[kept[0]] > X[kept[0]].median()).astype(int)
    pipe = Pipeline([("normalisation", StandardScaler()), ("modele", LogisticRegression(max_iter=2000))]).fit(X, y)
    model = LoadedModel(pipe=pipe, features=kept, seuil=0.0, score_kind="decision_function", k_alarme=K,
                        version="7", alias="champion", algorithme="LogisticRegression",
                        tags={"git_commit": "abc", "dataset": "dataset_v2"})
    prom = FakePrometheus(df[["epoch"] + RAW_COLUMNS])
    yield df, offline, model, prom
    prom.close()


def make_client(world, model="ok", url=None):
    df, offline, mdl, prom = world

    def loader():
        if model != "ok":
            raise ModelError(model)
        return mdl

    app = create_app(Settings(prometheus_url=url or prom.url, lag_s=10), loader=loader)
    return TestClient(app)


# ----------------------------------------------------------------------------- identité API = entraînement
@pytest.mark.parametrize("row", [40, 70, 130])         # 40 : un service arrêté ; 130 : deuxième segment
def test_score_api_egal_score_hors_ligne(world, row):
    df, offline, model, prom = world
    with make_client(world) as c:
        r = c.get("/predict", params={"at": int(df.at[row, "epoch"])})
    body = r.json()
    assert r.status_code == 200 and body["statut"] == "ok" and body["mode"] == "passe"
    expected = model.score(offline.loc[row - K + 1:row].fillna(0.0))
    assert np.max(np.abs(np.array(body["scores_recents"]) - expected)) < TOL
    assert abs(body["score"] - expected[-1]) < TOL
    assert body["anomalie"] == bool(expected[-1] >= model.seuil)
    assert body["alarme"] == bool((expected >= model.seuil).all())
    assert body["seuil"] == model.seuil and body["modele"]["version"] == "7"


def test_recent_features_egale_trois_fenetres_de_13_lignes(world):
    df, offline, *_ = world
    i = 70
    window = df.iloc[i - (WINDOW_ROWS + K - 1) + 1:i + 1][["epoch"] + RAW_COLUMNS]
    many = recent_features(window, K)
    for j, row in enumerate(range(i - K + 1, i + 1)):
        single = window_features(df.iloc[row - WINDOW_ROWS + 1:row + 1][["epoch"] + RAW_COLUMNS])
        assert np.max(np.abs(many.iloc[j].to_numpy() - single.to_numpy())) < TOL
        assert np.max(np.abs(many.iloc[j].to_numpy() - offline.loc[row].to_numpy())) < TOL


def test_instant_arrondi_aux_5_secondes_inferieures(world):
    df, *_ = world
    t = int(df.at[70, "epoch"])
    with make_client(world) as c:
        a, b = c.get("/predict", params={"at": t}).json(), c.get("/predict", params={"at": t + 3}).json()
    assert a == b and b["epoch"] == t


def test_mode_direct_utilise_maintenant_moins_le_decalage(world):
    df, _, model, prom = world
    t = int(df.at[70, "epoch"])
    res = predict(model, Settings(prometheus_url=prom.url, lag_s=10), at=None, now=t + 10 + 2)   # 12 s après t
    assert res.mode == "direct" and res.epoch == t and res.statut == "ok"


# ----------------------------------------------------------------------------- règle d'alarme
class Scripted(LoadedModel):
    """Modèle dont les scores sont imposés, pour tester la règle d'alarme seule."""
    scripted: list = []

    def score(self, X):
        return np.array(self.scripted, dtype=float)


@pytest.mark.parametrize("scores, anomalie, alarme", [
    ([0.0, 1.0, 1.0], True, False),      # 2 lignes sur 3 : pas d'alarme
    ([1.0, 1.0, 1.0], True, True),       # 3 lignes : alarme
    ([1.0, 1.0, 0.0], False, False),     # la dernière est normale
    ([0.5, 0.5, 0.5], True, True),       # égal au seuil = au-dessus (comme à l'entraînement : score >= seuil)
])
def test_regle_alarme_trois_lignes_consecutives(world, scores, anomalie, alarme):
    df, _, model, prom = world
    m = Scripted(**{**model.__dict__})
    m.scripted, m.seuil = scores, 0.5
    res = predict(m, Settings(prometheus_url=prom.url), at=int(df.at[70, "epoch"]))
    assert (res.anomalie, res.alarme) == (anomalie, alarme)


# ----------------------------------------------------------------------------- erreurs : jamais de score inventé
def test_trou_de_mesure_pas_de_score(world):
    df, _, _, prom = world
    prom.drop_prefix = ("rps_",)
    try:
        with make_client(world) as c:
            r = c.get("/predict", params={"at": int(df.at[70, "epoch"])})
    finally:
        prom.drop_prefix = ()
    assert r.status_code == 200
    b = r.json()
    assert b["statut"] == "trou_de_mesure" and b["score"] is None and b["alarme"] is None and "Locust" in b["raison"]


def test_prometheus_injoignable_503(world):
    with make_client(world, url="http://127.0.0.1:9") as c:
        r = c.get("/predict", params={"at": 1_700_000_300})
        h = c.get("/health")
    assert r.status_code == 503 and r.json()["statut"] == "prometheus_indisponible" and r.json()["score"] is None
    assert h.status_code == 200 and h.json()["prometheus"] == "injoignable"      # Prometheus n'empêche pas /health


def test_instant_dans_le_futur_refuse(world):
    with make_client(world) as c:
        assert c.get("/predict", params={"at": 4_000_000_000}).status_code == 422
        assert c.get("/predict", params={"at": -5}).status_code == 422


def test_modele_absent(world):
    with make_client(world, model="registre introuvable") as c:
        assert c.get("/live").status_code == 200                       # /live répond toujours
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["modele_charge"] is False and "registre" in h.json()["erreur"]
        assert c.get("/predict").status_code == 503
        assert c.get("/model").status_code == 503


# ----------------------------------------------------------------------------- les autres routes
def test_live_health_model(world):
    with make_client(world) as c:
        assert c.get("/live").json() == {"statut": "vivant"}
        h = c.get("/health")
        assert h.status_code == 200 and h.json()["modele_charge"] and h.json()["modele"]["version"] == "7"
        m = c.get("/model").json()
        assert m["registre"] == Settings().tracking_uri                        # sqlite par défaut : rien à masquer
        assert m["alias"] == "champion" and m["seuil"] == 0.0 and m["alarme_k_lignes"] == K and m["lien"]["git_commit"] == "abc"


def test_metrics_compte_les_predictions(world):
    df, *_ = world
    with make_client(world) as c:
        c.get("/predict", params={"at": int(df.at[70, "epoch"])})
        text = c.get("/metrics").text
    assert 'opssentinel_predictions_total{mode="passe",statut="ok"} 1.0' in text
    assert 'opssentinel_model_info{algorithme="LogisticRegression",alias="champion",version="7"} 1.0' in text
    assert "opssentinel_predict_duration_seconds_count 1.0" in text


def test_swagger_disponible_et_chaque_route_decrite(world):
    with make_client(world) as c:
        assert c.get("/docs").status_code == 200
        spec = c.get("/openapi.json").json()
    assert {"/live", "/health", "/model", "/predict", "/metrics"} <= set(spec["paths"])
    for path, methods in spec["paths"].items():
        for op in methods.values():
            assert op.get("summary") and op.get("description"), f"route {path} sans description"


def test_racine_redirige_vers_swagger(world):
    with make_client(world) as c:
        r = c.get("/", follow_redirects=False)
        assert r.status_code in (302, 307) and r.headers["location"] == "/docs"
        assert c.get("/").status_code == 200                           # en suivant la redirection : la page Swagger


def test_adresse_du_registre_sans_identifiants():
    from src.serving.app import public_uri
    assert public_uri("https://dagshub.com/u/r.mlflow") == "https://dagshub.com/u/r.mlflow"
    assert public_uri("https://nom:jeton@dagshub.com:8443/u/r.mlflow?x=1") == "https://dagshub.com:8443/u/r.mlflow"
    assert public_uri("sqlite:////mlruns/mlflow.db") == "sqlite:////mlruns/mlflow.db"


def test_configuration_incompatible_refusee():
    good = {"features": ["dev_cpu_db"], "seuil": 0.0, "score": "decision_function", "alarme_k_lignes": 3}
    with pytest.raises(ModelError, match="incomplète"):
        check_config({"features": ["a"]})
    with pytest.raises(ModelError, match="type de score"):
        check_config({**good, "score": "autre"})
    with pytest.raises(ModelError, match="ne produit pas"):
        check_config({**good, "features": ["feature_inexistante"]})


# ----------------------------------------------------------------------------- métriques et prédicteur automatique
def metric_value(text, name, labels=""):
    for line in text.splitlines():
        if line.startswith(name + labels + " ") or (not labels and line.startswith(name + " ")):
            return float(line.rsplit(" ", 1)[1])
    return None


def test_metriques_demarrent_sans_donnee_puis_exposent_seuil_et_version_d_image(world):
    df, _, model, prom = world
    app = create_app(Settings(prometheus_url=prom.url, image_sha="abc1234567"), loader=lambda: model)
    with TestClient(app) as c:
        text = c.get("/metrics").text
    import math
    assert math.isnan(metric_value(text, "opssentinel_last_score")) and math.isnan(metric_value(text, "opssentinel_alarm"))
    assert metric_value(text, "opssentinel_threshold") == model.seuil
    assert metric_value(text, "opssentinel_build_info", '{image_sha="abc1234567"}') == 1.0
    assert math.isnan(metric_value(text, "opssentinel_last_prediction_timestamp_seconds"))   # aucune prédiction directe


def test_prediction_directe_met_a_jour_score_alarme_et_heure(world, monkeypatch):
    df, _, model, prom = world
    import src.serving.app as app_module
    fake = app_module.Prediction(epoch=1, instant_utc="", mode="direct", statut="ok", score=1.5, seuil=0.0,
                                 anomalie=True, alarme=True)
    monkeypatch.setattr(app_module, "predict", lambda *a, **k: fake)
    with make_client(world) as c:
        before = time.time()
        assert c.get("/predict").status_code == 200
        text = c.get("/metrics").text
    assert metric_value(text, "opssentinel_last_score") == 1.5 and metric_value(text, "opssentinel_alarm") == 1.0
    assert metric_value(text, "opssentinel_last_prediction_timestamp_seconds") >= before


def test_prediction_directe_sans_score_remet_score_et_alarme_a_nan(world, monkeypatch):
    import math
    import src.serving.app as app_module
    ok = app_module.Prediction(epoch=1, instant_utc="", mode="direct", statut="ok", score=1.5, seuil=0.0, anomalie=True, alarme=True)
    trou = app_module.Prediction(epoch=2, instant_utc="", mode="direct", statut="trou_de_mesure", raison="x")
    results = iter([ok, trou])
    monkeypatch.setattr(app_module, "predict", lambda *a, **k: next(results))
    with make_client(world) as c:
        c.get("/predict"); c.get("/predict")
        text = c.get("/metrics").text
    assert math.isnan(metric_value(text, "opssentinel_last_score")) and math.isnan(metric_value(text, "opssentinel_alarm"))
    assert metric_value(text, "opssentinel_predictions_total", '{mode="direct",statut="trou_de_mesure"}') == 1.0


def test_predicteur_automatique_predit_seul_survit_aux_erreurs_et_s_arrete(world, monkeypatch):
    import threading
    import src.serving.app as app_module
    df, _, model, prom = world
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("panne simulée")
        return app_module.Prediction(epoch=calls["n"], instant_utc="", mode="direct", statut="ok", score=0.1, seuil=0.0,
                                     anomalie=True, alarme=False)

    monkeypatch.setattr(app_module, "predict", flaky)
    app = create_app(Settings(prometheus_url=prom.url, autopredict_interval_s=0.05), loader=lambda: model)
    with TestClient(app) as c:
        deadline = time.time() + 10
        while calls["n"] < 4 and time.time() < deadline:
            time.sleep(0.05)
        text = c.get("/metrics").text
        assert any(t.name == "autopredict" and t.is_alive() for t in threading.enumerate())
    assert calls["n"] >= 4, "le prédicteur doit continuer après l'erreur"
    assert metric_value(text, "opssentinel_predictions_total", '{mode="direct",statut="erreur_interne"}') == 1.0
    assert metric_value(text, "opssentinel_predictions_total", '{mode="direct",statut="ok"}') >= 2.0
    assert not any(t.name == "autopredict" and t.is_alive() for t in threading.enumerate()), "arrêté avec l'API"


def test_predicteur_automatique_desactive_par_defaut(world):
    import threading
    with make_client(world):
        assert not any(t.name == "autopredict" for t in threading.enumerate())
    assert Settings().autopredict_interval_s == 0 and Settings().image_sha == "dev"
