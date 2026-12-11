"""Détection de dérive, partie sans Evidently : seuil, données récentes, exclusion des alarmes, référence, service, métriques."""
import gzip
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from prometheus_client import CollectorRegistry, generate_latest

from src.features.baseline_features import build_features
from src.features.live import INFRA_COLUMNS, LOCUST_COLUMNS, RAW_COLUMNS
from src.monitoring import drift_data as dd
from src.monitoring import drift_service as svc
from src.monitoring.drift import DriftResult

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_drift_reference as ref_script  # noqa: E402
from test_live_features import make_frame  # noqa: E402


# ----------------------------------------------------------------------------- seuil
def test_seuil_30_pourcent_en_nombre_de_features():
    assert dd.min_drifted_features(63) == 19          # 19/63 = 30,2 % : oui ; 18/63 = 28,6 % : non
    assert 18 / 63 < dd.SHARE_THRESHOLD <= 19 / 63
    assert dd.min_drifted_features(85) == 26 and dd.min_drifted_features(60) == 18 and dd.min_drifted_features(10) == 3


def test_resultat_derive_a_la_frontiere():
    base = dict(statut="ok", n_features=63)
    assert DriftResult(**base, n_drifted=18).derive is False
    assert DriftResult(**base, n_drifted=19).derive is True
    assert DriftResult(statut="donnees_insuffisantes", n_features=63, n_drifted=63).derive is False


# ----------------------------------------------------------------------------- périodes d'alarme
def ev(kind, epoch):
    return {"evenement": kind, "epoch": epoch}


def rows(epochs):
    return pd.DataFrame({"epoch": epochs, "f": 1.0})


def test_periodes_d_alarme_avec_marge_et_alarme_en_cours():
    assert dd.alarm_intervals([ev("alarme_debut", 1000), ev("alarme_fin", 1100)], margin_s=120) == [(1000, 1220)]
    assert dd.alarm_intervals([ev("alarme_debut", 1000)], margin_s=120, now=5000) == [(1000, 5120)]          # encore active
    assert dd.alarm_intervals([ev("alarme_fin", 1100)], margin_s=120) == [(-math.inf, 1220)]                 # début inconnu : on écarte plus


def test_lignes_d_alarme_retirees():
    r = rows(range(900, 1400, 5))
    kept = dd.exclude_alarm_periods(r, [ev("alarme_debut", 1000), ev("alarme_fin", 1100)], margin_s=120)
    assert kept["epoch"].min() == 900 and not kept["epoch"].between(1000, 1220).any()
    assert len(kept) == len(r) - len(range(1000, 1225, 5))
    assert len(dd.exclude_alarm_periods(r, [], margin_s=120)) == len(r)                                     # pas d'événement : rien retiré


# ----------------------------------------------------------------------------- données récentes
def raw_window(n=400):
    df = make_frame()
    return df[["epoch"] + RAW_COLUMNS].iloc[:n].reset_index(drop=True)


def test_features_recentes_identiques_a_celles_de_l_entrainement():
    raw = raw_window()
    feats = list(build_features(raw.assign(segment_id=0))[0].columns)[:10]
    got = dd.live_feature_rows(raw, feats)
    segment = raw.iloc[dd.GAP_MARGIN_ROWS:].reset_index(drop=True).assign(segment_id=0)     # les 60 s du début sont écartées
    X, elig = build_features(segment)
    expected = X.loc[elig, feats]
    assert len(got) == len(expected) > 0
    assert np.allclose(got[feats].to_numpy(), expected.to_numpy(), equal_nan=True)
    assert (got["epoch"].to_numpy() == segment.loc[elig, "epoch"].to_numpy()).all()


def test_trou_de_mesure_coupe_les_segments_et_ecarte_60_s_apres():
    raw = raw_window(300)
    raw.loc[100:110, INFRA_COLUMNS] = np.nan                                  # trou de mesure
    raw.loc[100:110, LOCUST_COLUMNS] = np.nan
    feats = list(build_features(raw_window(300).assign(segment_id=0))[0].columns)[:5]
    got = dd.live_feature_rows(raw, feats)
    hole_end = raw.at[110, "epoch"]
    assert not got["epoch"].between(raw.at[100, "epoch"], hole_end + (dd.GAP_MARGIN_ROWS - 1) * 5).any()
    assert (got["epoch"] > hole_end).any() and (got["epoch"] < raw.at[100, "epoch"]).any()


def test_fenetre_vide_ou_trop_courte_ne_donne_aucune_ligne():
    raw = raw_window(300)
    raw[INFRA_COLUMNS] = np.nan
    assert len(dd.live_feature_rows(raw, ["dev_cpu_webui"])) == 0


# ----------------------------------------------------------------------------- référence : train normal seulement
def test_reference_ne_contient_que_le_train_normal():
    raw = make_frame()[["epoch"] + RAW_COLUMNS].iloc[:300].reset_index(drop=True)
    n = len(raw)
    split = np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4))
    y = np.zeros(n, dtype=int)
    y[40:55] = 1                                                              # un incident dans le train
    df = raw.assign(split=split, y_anomaly=y, segment_id=0)
    feats = ["dev_cpu_webui", "dev_load"]
    out = ref_script.build_reference(df, feats)
    X, elig = build_features(df)
    keep = (df["split"] == "train").to_numpy() & (df["y_anomaly"] == 0).to_numpy() & elig
    assert len(out) == int(keep.sum()) and 0 < len(out) < n // 2 - 15
    assert np.allclose(out.to_numpy(), X.loc[keep, feats].to_numpy())


def test_le_script_refuse_un_autre_jeu_de_donnees():
    code = (ROOT / "scripts" / "build_drift_reference.py").read_text(encoding="utf-8")
    assert 'ALLOWED_DATASET = "dataset_v2.parquet"' in code
    assert 'path.name != ALLOWED_DATASET' in code and 'split"] == "train"' in code and 'y_anomaly"] == 0' in code


# ----------------------------------------------------------------------------- service
NOW = float(int(time.time()))


class Fake:
    def __init__(self, n_rows=300, fail=None, events=None, events_fail=False):
        self.n_rows, self.fail, self.events, self.events_fail = n_rows, fail, events or [], events_fail
        self.computed = None

    def fetch_rows(self, features, now):
        if self.fail:
            raise RuntimeError(self.fail)
        return pd.DataFrame({"epoch": np.arange(int(now) - 5 * self.n_rows, int(now), 5), **{f: 0.0 for f in features}})

    def fetch_events(self):
        if self.events_fail:
            raise OSError("API injoignable")
        return self.events

    def compute(self, reference, current, features, report_path=None):
        self.computed = current
        if report_path:
            Path(report_path).write_text("<html>rapport</html>", encoding="utf-8")
        return DriftResult(statut="ok", n_features=len(features), n_drifted=20, share=20 / len(features),
                           drifted=features[:20], rows_current=len(current), rows_reference=len(reference))


def runner(tmp_path, fake, n=63):
    feats = [f"f{i}" for i in range(n)]
    reg = CollectorRegistry()
    m = svc.make_metrics(reg)
    svc.init_metrics(m, n)
    return svc.DriftRunner(feats, pd.DataFrame({f: [0.0] * 10 for f in feats}), tmp_path, m, fake.fetch_rows, fake.fetch_events,
                           fake.compute, clock=lambda: NOW), reg


def value(reg, name, labels=""):
    for line in generate_latest(reg).decode().splitlines():
        if line.startswith(name + labels + " "):
            return float(line.split()[-1])
    raise KeyError(name + labels)


def test_calcul_reussi_expose_les_metriques_et_ecrit_rapport_et_recommandation(tmp_path):
    r, reg = runner(tmp_path, Fake())
    res = r.run_once()
    assert res.derive and value(reg, "opssentinel_drift_features") == 20 and value(reg, "opssentinel_drift_features_total") == 63
    assert value(reg, "opssentinel_drift_share") == pytest.approx(20 / 63) and value(reg, "opssentinel_drift_rows_current") == 300
    assert value(reg, "opssentinel_drift_last_run_timestamp_seconds") == NOW
    assert value(reg, "opssentinel_drift_runs_total", '{statut="ok"}') == 1.0
    archive = tmp_path / f"derive_{svc.utc_stamp(NOW)}.html.gz"
    assert (tmp_path / "latest.html").read_text(encoding="utf-8") == "<html>rapport</html>"
    assert archive.exists() and gzip.decompress(archive.read_bytes()) == b"<html>rapport</html>"     # dérive détectée : archivée
    reco = json.loads((tmp_path / "derniere_recommandation.json").read_text(encoding="utf-8"))
    assert reco["derive_detectee"] is True and reco["seuil_features"] == 19 and reco["features_en_derive"] == 20
    assert "docs/derive.md" in reco["recommandation"] and "Rien n'est lancé automatiquement" in reco["recommandation"]


def test_pas_assez_de_lignes_pas_de_chiffre_invente(tmp_path):
    fake = Fake(n_rows=50)
    r, reg = runner(tmp_path, fake)
    res = r.run_once()
    assert res.statut == "donnees_insuffisantes" and fake.computed is None            # Evidently n'est même pas appelé
    assert math.isnan(value(reg, "opssentinel_drift_share")) and value(reg, "opssentinel_drift_rows_current") == 50
    assert value(reg, "opssentinel_drift_runs_total", '{statut="donnees_insuffisantes"}') == 1.0
    reco = json.loads((tmp_path / "derniere_recommandation.json").read_text(encoding="utf-8"))
    assert reco["derive_detectee"] is False and reco["part_en_derive"] is None and "minimum 200" in reco["raison"]


def test_prometheus_injoignable_et_le_service_survit(tmp_path):
    ok_fetch = Fake().fetch_rows
    r, reg = runner(tmp_path, Fake())
    assert r.run_once().statut == "ok" and value(reg, "opssentinel_drift_share") == pytest.approx(20 / 63)
    r.fetch_rows = Fake(fail="connexion refusée").fetch_rows
    assert r.run_once().statut == "prometheus_indisponible"
    assert math.isnan(value(reg, "opssentinel_drift_share")), "l'ancienne part de dérive ne doit pas rester affichée"
    assert math.isnan(value(reg, "opssentinel_drift_features"))
    assert value(reg, "opssentinel_drift_last_run_timestamp_seconds") == NOW, "l'heure du dernier calcul RÉUSSI reste celle du dernier succès"
    r.fetch_rows = ok_fetch
    assert r.run_once().statut == "ok" and value(reg, "opssentinel_drift_share") == pytest.approx(20 / 63)   # il se rétablit


def test_marge_de_deux_minutes_apres_la_fin_d_une_alarme_par_defaut():
    assert dd.ALARM_MARGIN_S == 120
    r = rows(range(1000, 1400, 5))
    kept = dd.exclude_alarm_periods(r, [ev("alarme_debut", 1100), ev("alarme_fin", 1150)])          # marge par défaut
    assert 1269 not in set(kept["epoch"]) and 1270 not in set(kept["epoch"]) and 1275 in set(kept["epoch"])


def test_les_lignes_d_alarme_sont_retirees_avant_le_calcul_et_l_api_injoignable_est_signalee(tmp_path):
    now = NOW
    fake = Fake(events=[ev("alarme_debut", now - 600), ev("alarme_fin", now - 500)])
    r, _ = runner(tmp_path, fake)
    r.run_once()
    assert not fake.computed["epoch"].between(now - 600, now - 500 + dd.ALARM_MARGIN_S).any()
    fake2 = Fake(events_fail=True)
    r2, _ = runner(tmp_path / "b", fake2)
    r2.run_once()
    assert json.loads((tmp_path / "b" / "derniere_recommandation.json").read_text(encoding="utf-8"))["alarmes_exclues"] is False


def test_une_erreur_de_calcul_ne_tue_pas_le_service(tmp_path):
    fake = Fake()
    fake.compute = lambda *a, **k: (_ for _ in ()).throw(ValueError("boum"))
    r, reg = runner(tmp_path, fake)
    assert r.run_once().statut == "erreur_interne"
    assert value(reg, "opssentinel_drift_runs_total", '{statut="erreur_interne"}') == 1.0


def test_metriques_au_demarrage_nan_et_pas_de_calcul():
    reg = CollectorRegistry()
    m = svc.make_metrics(reg)
    svc.init_metrics(m, 63)
    assert math.isnan(value(reg, "opssentinel_drift_share")) and value(reg, "opssentinel_drift_features_total") == 63
    assert value(reg, "opssentinel_drift_runs_total", '{statut="ok"}') == 0.0


def test_vieux_rapports_supprimes(tmp_path):
    import os
    for i in range(5):
        p = tmp_path / f"derive_2027010{i}T000000Z.html.gz"
        p.write_text("x")
    old = tmp_path / "derive_20260101T000000Z.html.gz"
    old.write_text("x")
    os.utime(old, (1_000_000, 1_000_000))
    removed = svc.prune_reports(tmp_path, now=time.time(), keep=3, days=30)
    left = sorted(p.name for p in tmp_path.glob("derive_*.html.gz"))
    assert removed == 3 and left == ["derive_20270102T000000Z.html.gz", "derive_20270103T000000Z.html.gz", "derive_20270104T000000Z.html.gz"]


# ----------------------------------------------------------------------------- garde-fous
def code_only(name):
    """Le code d'un fichier sans ses docstrings ni commentaires (ils peuvent citer ce qu'il est interdit de faire)."""
    import ast
    tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr)                 and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body.pop(0)
            node.body = node.body or [ast.Pass()]
    return ast.unparse(tree).lower()


def test_aucun_acces_au_test_externe_aux_demos_ni_aux_secrets():
    for name in ("src/monitoring/drift_data.py", "src/monitoring/drift_service.py", "src/monitoring/drift.py", "scripts/build_drift_reference.py"):
        code = code_only(name)
        for forbidden in ("test_externe", "--external", "dataset_v3", "data/demo", "demo-", "token", "password"):
            assert forbidden not in code, (name, forbidden)


def test_pas_de_declenchement_automatique_du_pipeline():
    code = code_only("src/monitoring/drift_service.py")
    for forbidden in ("subprocess", "workflow", "github", "os.system", "post"):
        assert forbidden not in code, forbidden


def test_archive_horaire_sans_derive(tmp_path):
    """Sans dérive : une archive par heure au plus (le rapport pèse 7,7 Mo) ; `latest.html` est toujours à jour."""
    fake = Fake()

    def compute(ref, cur, feats, report_path=None):
        Path(report_path).write_text("<html>r</html>", encoding="utf-8")
        return DriftResult(statut="ok", n_features=len(feats), n_drifted=3, share=3 / len(feats),
                           rows_current=len(cur), rows_reference=len(ref))
    fake.compute = compute
    r, _ = runner(tmp_path, fake)
    r.run_once()
    r.run_once()                                                               # même instant : pas de seconde archive
    assert len(list(tmp_path.glob("derive_*.html.gz"))) == 1
    reco = json.loads((tmp_path / "derniere_recommandation.json").read_text(encoding="utf-8"))
    assert reco["derive_detectee"] is False and reco["rapport"] == "latest.html"
