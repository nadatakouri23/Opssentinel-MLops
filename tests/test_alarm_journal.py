"""Le journal des alarmes : début et fin d'alarme, contributions exactes, route /alarmes, logs JSON, aucune donnée sensible."""
import json
import logging

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import src.serving.app as app_module
from src.serving.app import Prediction, create_app
from src.serving.journal import LOGGER_NAME, AlarmJournal
from src.serving.model import LoadedModel
from src.serving.settings import Settings
from test_api import world  # noqa: F401  (fixture : faux Prometheus + vrai petit modèle)

FEATURES = ["f0", "f1", "f2", "f3", "f4", "f5"]


def hand_model():
    """Exemple calculé à la main.

    valeurs      [10,   4,  7,  2, 25,  0]      moyennes [8, 5, 7, 0, 10, 3]      écarts-types [2, 2, 1, 1, 5, 3]
    normalisées  [ 1, -0.5, 0,  2,  3, -1]      coefficients [0.5, 2, 3, -1, 0.4, -0.4]
    contributions = coefficient × normalisée = [0.5, -1.0, 0.0, -2.0, 1.2, 0.4]      ordonnée à l'origine 0.25
    score = 0.25 + (0.5 - 1.0 + 0 - 2.0 + 1.2 + 0.4) = -0.65
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 6)), columns=FEATURES)
    scaler = StandardScaler().fit(X)
    scaler.mean_, scaler.scale_ = np.array([8., 5, 7, 0, 10, 3]), np.array([2., 2, 1, 1, 5, 3])
    lr = LogisticRegression().fit(X.to_numpy(), (X["f0"] > 0).astype(int))
    lr.coef_, lr.intercept_ = np.array([[0.5, 2, 3, -1, 0.4, -0.4]]), np.array([0.25])
    pipe = Pipeline([("normalisation", scaler), ("modele", lr)])
    return LoadedModel(pipe=pipe, features=FEATURES, seuil=0.0, score_kind="decision_function", k_alarme=3,
                       version="3", alias="champion", algorithme="LogisticRegression")


ROW = pd.Series([10., 4, 7, 2, 25, 0], index=FEATURES)


def pred(epoch, alarme, score=1.0, mode="direct", statut="ok"):
    ok = statut == "ok"
    return Prediction(epoch=epoch, instant_utc="", mode=mode, statut=statut, k_alarme=3,
                      score=score if ok else None, seuil=0.0 if ok else None,
                      anomalie=alarme if ok else None, alarme=alarme if ok else None)


class Collect(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def lines():
    handler = Collect()
    logger = logging.getLogger(LOGGER_NAME)
    logger.addHandler(handler)
    yield handler.lines
    logger.removeHandler(handler)


# ----------------------------------------------------------------------------- contributions
def test_contributions_calculees_a_la_main():
    m = hand_model()
    assert m.score(pd.DataFrame([ROW]))[0] == pytest.approx(-0.65)
    out = m.expliquer(ROW)
    assert out["disponible"] is True
    got = [(c["feature"], c["contribution"]) for c in out["contributions"]]
    assert [g[0] for g in got] == ["f4", "f0", "f5", "f2", "f1"]               # f3 (-2.0) est la 6e : exclue
    assert [g[1] for g in got] == pytest.approx([1.2, 0.5, 0.4, 0.0, -1.0])
    first = out["contributions"][0]
    assert first["valeur_normalisee"] == pytest.approx(3.0) and first["coefficient"] == pytest.approx(0.4)


def test_somme_des_contributions_plus_ordonnee_egale_le_score():
    m = hand_model()
    allc = m.expliquer(ROW, n=6)["contributions"]
    assert sum(c["contribution"] for c in allc) + 0.25 == pytest.approx(m.score(pd.DataFrame([ROW]))[0])


def test_modele_non_lineaire_le_dit_et_n_invente_rien():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(60, 6)), columns=FEATURES)
    rf = Pipeline([("modele", RandomForestClassifier(n_estimators=5, random_state=0))]).fit(X, (X["f0"] > 0).astype(int))
    m = LoadedModel(pipe=rf, features=FEATURES, seuil=0.5, score_kind="predict_proba[:, 1]", k_alarme=3, algorithme="RandomForestClassifier")
    out = m.expliquer(ROW)
    assert out["disponible"] is False and out["contributions"] is None
    assert "RandomForestClassifier" in out["explication"] and "non linéaire" in out["explication"]


# ----------------------------------------------------------------------------- début et fin
def test_un_debut_et_une_fin_donnent_deux_evenements_dans_les_logs(lines):
    j, m = AlarmJournal(image_sha="abc123"), hand_model()
    seq = [(100, False, -1.0), (105, False, -1.0), (110, True, 1.0), (115, True, 3.5), (120, True, 2.0), (125, False, -2.0), (130, False, -1.0)]
    out = [j.observe(pred(e, a, s), m, ROW) for e, a, s in seq]
    assert [o["evenement"] if o else None for o in out] == [None, None, "alarme_debut", None, None, "alarme_fin", None]
    debut, fin = [o for o in out if o]
    assert debut["epoch"] == 110 and debut["score"] == 1.0 and debut["seuil"] == 0.0 and debut["duree_s"] is None
    assert fin["epoch"] == 125 and fin["duree_s"] == 15 and fin["score_max"] == 3.5
    assert debut["modele"] == {"version": "3", "alias": "champion", "algorithme": "LogisticRegression"}
    assert debut["image_sha"] == "abc123" and len(debut["contributions"]) == 5
    assert len(lines) == 2 and [json.loads(x)["evenement"] for x in lines] == ["alarme_debut", "alarme_fin"]
    assert not j.active


def test_pas_de_faux_evenement():
    j, m = AlarmJournal(), hand_model()
    assert j.observe(pred(100, True, mode="passe"), m, ROW) is None and not j.events()        # le mode passé n'y touche jamais
    assert j.observe(pred(105, None, statut="trou_de_mesure"), m, None) is None                # pas de score : rien
    j.observe(pred(110, True), m, ROW)
    assert j.observe(pred(115, None, statut="trou_de_mesure"), m, None) is None                # un trou ne termine pas l'alarme
    assert j.active
    assert j.observe(pred(100, False), m, ROW) is None and j.active                            # prédiction plus ancienne ignorée
    assert [e["evenement"] for e in j.events()] == ["alarme_debut"]


def test_alarme_deja_active_au_demarrage_donne_un_debut():
    j = AlarmJournal()
    assert j.observe(pred(100, True), hand_model(), ROW)["evenement"] == "alarme_debut"


def test_modele_non_lineaire_dans_l_evenement_contributions_null():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(60, 6)), columns=FEATURES)
    rf = Pipeline([("modele", RandomForestClassifier(n_estimators=5, random_state=0))]).fit(X, (X["f0"] > 0).astype(int))
    m = LoadedModel(pipe=rf, features=FEATURES, seuil=0.5, score_kind="predict_proba[:, 1]", k_alarme=3, algorithme="RandomForestClassifier")
    ev = AlarmJournal().observe(pred(100, True), m, ROW)
    assert ev["contributions"] is None and "non linéaire" in ev["explication"]


def test_le_journal_garde_les_50_derniers():
    j, m = AlarmJournal(), hand_model()
    for i in range(60):                           # 60 débuts + 60 fins = 120 événements
        j.observe(pred(1000 + 10 * i, True), m, ROW)
        j.observe(pred(1005 + 10 * i, False), m, ROW)
    ev = j.events()
    assert len(ev) == 50 and ev[-1]["epoch"] == 1005 + 590 and ev[0]["epoch"] < ev[-1]["epoch"]


# ----------------------------------------------------------------------------- route /alarmes et métrique
def client_with(world, model, monkeypatch, results):
    df, _, _, prom = world
    seq = iter(results)
    monkeypatch.setattr(app_module, "predict", lambda *a, **k: next(seq))
    return TestClient(create_app(Settings(prometheus_url=prom.url, image_sha="deadbeef"), loader=lambda: model))


def with_row(p):
    p._ligne = ROW
    return p


def test_route_alarmes_champs_et_metrique(world, monkeypatch, lines):
    results = [with_row(pred(200, False)), with_row(pred(205, True, 1.5)), with_row(pred(210, True, 2.5)), with_row(pred(215, False, -1))]
    with client_with(world, hand_model(), monkeypatch, results) as c:
        assert c.get("/alarmes").json()["evenements"] == [] and c.get("/alarmes").json()["alarme_en_cours"] is False
        for _ in results[:2]:
            c.get("/predict")
        mid = c.get("/alarmes").json()
        assert mid["alarme_en_cours"] is True and mid["nombre"] == 1
        for _ in results[2:]:
            c.get("/predict")
        body = c.get("/alarmes").json()
        text = c.get("/metrics").text
        docs = c.get("/openapi.json").json()
    assert body["alarme_en_cours"] is False and body["nombre"] == 2 and body["journal_depuis_utc"].endswith("Z")
    debut, fin = body["evenements"]
    assert set(debut) == {"evenement", "heure_utc", "epoch", "score", "seuil", "k_alarme", "modele", "image_sha",
                          "contributions", "explication", "duree_s", "score_max"}
    assert debut["evenement"] == "alarme_debut" and debut["image_sha"] == "deadbeef" and debut["heure_utc"] == "1970-01-01T00:03:25Z"
    assert set(debut["contributions"][0]) == {"feature", "contribution", "valeur_normalisee", "coefficient"}
    assert fin["evenement"] == "alarme_fin" and fin["duree_s"] == 10 and fin["score_max"] == 2.5
    assert 'opssentinel_alarm_events_total{evenement="alarme_debut"} 1.0' in text
    assert 'opssentinel_alarm_events_total{evenement="alarme_fin"} 1.0' in text
    assert "/alarmes" in docs["paths"] and docs["paths"]["/alarmes"]["get"]["description"]
    assert [json.loads(x)["epoch"] for x in lines] == [205, 215]


def test_route_alarmes_sans_alarme_et_metrique_a_zero(world, monkeypatch):
    with client_with(world, hand_model(), monkeypatch, []) as c:
        assert c.get("/alarmes").json()["nombre"] == 0
        text = c.get("/metrics").text
    assert 'opssentinel_alarm_events_total{evenement="alarme_debut"} 0.0' in text


def test_prediction_passee_ne_touche_pas_au_journal(world, monkeypatch):
    results = [with_row(pred(300, True, mode="passe"))]
    with client_with(world, hand_model(), monkeypatch, results) as c:
        c.get("/predict", params={"at": 300})
        assert c.get("/alarmes").json()["nombre"] == 0


def test_journal_avec_le_vrai_calcul_les_contributions_expliquent_le_score(world):
    """Sans simulation de la prédiction : la ligne de features vient du vrai calcul et la somme redonne le score."""
    from src.serving.app import predict
    df, _, model, prom = world
    t = int(df.at[70, "epoch"])
    res = predict(model, Settings(prometheus_url=prom.url, lag_s=10), at=None, now=t + 12)
    assert res.statut == "ok" and res._ligne is not None
    allc = model.expliquer(res._ligne, n=len(model.features))["contributions"]
    assert sum(c["contribution"] for c in allc) + model.pipe.steps[-1][1].intercept_[0] == pytest.approx(res.score)


# ----------------------------------------------------------------------------- aucune donnée sensible
def test_evenement_sans_donnee_sensible_ni_reglage():
    ev = AlarmJournal(image_sha="abc123").observe(pred(100, True), hand_model(), ROW)
    text = json.dumps(ev).lower()
    for forbidden in ("token", "password", "http", "mlflow", "dagshub", "secret", "@"):
        assert forbidden not in text, forbidden
    assert {c["feature"] for c in ev["contributions"]} <= set(FEATURES)


def test_la_prediction_n_est_pas_modifiee_par_le_journal(world):
    """Le journal observe : la réponse /predict est celle d'avant (le champ privé n'est jamais exposé)."""
    df, _, model, prom = world
    t = int(df.at[70, "epoch"])
    res = app_module.predict(model, Settings(prometheus_url=prom.url, lag_s=10), at=t)
    assert "_ligne" not in res.model_dump() and "_ligne" not in json.loads(res.model_dump_json())
