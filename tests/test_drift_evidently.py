"""Calcul de dérive avec Evidently. Ces tests tournent dans l'environnement du service de dérive (requirements-drift.txt, pandas 2.x),
c'est-à-dire dans le job `derive` du CI ; dans l'environnement de l'API (pandas 3) Evidently ne s'importe pas : ils sont sautés.
"""
import numpy as np
import pandas as pd
import pytest


evidently = pytest.importorskip("evidently", reason="Evidently n'est installé que dans l'environnement du service de dérive")

from src.monitoring.drift import compute_drift  # noqa: E402
from src.monitoring.drift_data import min_drifted_features  # noqa: E402

N, N_REF, N_CUR = 63, 1500, 300
FEATURES = [f"f{i}" for i in range(N)]


def frames(shifted=0, shift=5.0, seed=0):
    rng = np.random.default_rng(seed)
    ref = pd.DataFrame(rng.normal(size=(N_REF, N)), columns=FEATURES)
    cur = pd.DataFrame(rng.normal(size=(N_CUR, N)), columns=FEATURES)
    cur[FEATURES[:shifted]] += shift
    return ref, cur


def test_sans_derive_le_seuil_n_est_pas_atteint():
    ref, cur = frames(shifted=0)
    r = compute_drift(ref, cur, FEATURES)
    assert r.statut == "ok" and r.n_features == N and r.n_drifted < min_drifted_features(N) and not r.derive
    assert r.rows_current == N_CUR and r.rows_reference == N_REF


def test_frontiere_18_features_non_19_features_oui():
    ref, cur = frames(shifted=18)
    r18 = compute_drift(ref, cur, FEATURES)
    assert set(r18.drifted) == set(FEATURES[:18]) and r18.n_drifted == 18 and r18.share == pytest.approx(18 / 63) and not r18.derive
    ref, cur = frames(shifted=19)
    r19 = compute_drift(ref, cur, FEATURES)
    assert set(r19.drifted) == set(FEATURES[:19]) and r19.n_drifted == 19 and r19.share == pytest.approx(19 / 63) and r19.derive


def test_seules_les_features_du_modele_sont_comptees_et_le_rapport_est_ecrit(tmp_path):
    ref, cur = frames(shifted=30)
    ref["autre_colonne"], cur["autre_colonne"] = 0.0, 100.0                     # hors modèle : ignorée même si elle dérive
    out = tmp_path / "sous" / "rapport.html"
    r = compute_drift(ref, cur, FEATURES, report_path=out)
    assert "autre_colonne" not in r.drifted and r.n_features == N and r.n_drifted == 30
    html = out.read_text(encoding="utf-8")
    assert html.lstrip().lower().startswith("<") and "f0" in html and out.stat().st_size > 100_000


def test_service_complet_avec_le_vrai_calcul(tmp_path):
    """Le service avec le VRAI Evidently : métriques, rapport, recommandation (petit exemple de 10 features)."""
    import json
    from prometheus_client import CollectorRegistry, generate_latest
    from src.monitoring import drift_service as svc

    feats = FEATURES[:10]
    ref, cur = frames(shifted=4)
    reg = CollectorRegistry()
    m = svc.make_metrics(reg)
    svc.init_metrics(m, len(feats))
    cur = cur.assign(epoch=np.arange(1_800_000_000 - 5 * N_CUR, 1_800_000_000, 5))
    runner = svc.DriftRunner(feats, ref[feats], tmp_path, m, lambda f, now: cur[["epoch", *f]], lambda: [], compute_drift,
                             clock=lambda: 1_800_000_000.0)
    res = runner.run_once()
    assert res.derive and res.n_drifted == 4                                    # 4 sur 10 = 40 % >= 30 %
    text = generate_latest(reg).decode()
    assert "opssentinel_drift_features 4.0" in text and "opssentinel_drift_features_total 10.0" in text
    assert (tmp_path / "latest.html").stat().st_size > 50_000
    reco = json.loads((tmp_path / "derniere_recommandation.json").read_text(encoding="utf-8"))
    assert reco["derive_detectee"] is True and reco["seuil_features"] == 3 and sorted(reco["liste_features_en_derive"]) == feats[:4]


def test_seuil_par_feature_un_quart_d_ecart_type():
    """Un décalage de 0,1 écart-type n'est pas de la dérive ; 0,45 en est (seuil de distance : 0,25 écart-type, bruit d'échantillonnage compris)."""
    from src.monitoring.drift_data import FEATURE_DISTANCE
    assert FEATURE_DISTANCE == 0.25
    ref, small = frames(shifted=40, shift=0.1)
    assert compute_drift(ref, small, FEATURES).n_drifted == 0
    ref, big = frames(shifted=40, shift=0.45)
    assert compute_drift(ref, big, FEATURES).n_drifted == 40
