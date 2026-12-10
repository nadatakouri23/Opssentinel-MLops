"""Les features calculées EN DIRECT doivent être identiques à celles de l'entraînement.

Test prioritaire : si une seule feature diffère, le modèle reçoit en production des valeurs qu'il n'a jamais
vues à l'entraînement, et se trompe sans prévenir.

  1. rejeu synthétique (toujours exécuté) : fenêtres de 13 lignes contre le calcul d'entraînement
  2. rejeu de dataset_v2 réel (ignoré si les données ne sont pas là : `dvc pull`)
  3. faux serveur Prometheus : toute la chaîne (requêtes -> colonnes -> features), sans Docker
  4. règles de fenêtre, requêtes et noms partagés
"""
import importlib.util
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.baseline_features import build_features
from src.features.live import (INFRA_COLUMNS, LOCUST_COLUMNS, RAW_COLUMNS, RAW_TO_SHORT, WINDOW_ROWS, compute_features,
                               fetch_raw_window, window_features, window_problem)
from src.ingestion.prometheus_queries import METRICS, SVC

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-9
BASE_EPOCH = 1_800_000_000          # multiple de 5 s


# ----------------------------------------------------------------------------- données synthétiques
def make_frame(seed=0, rows_per_segment=80, segments=2) -> pd.DataFrame:
    """Données réalistes en forme : zéros, valeurs absentes (service arrêté, erreurs jamais vues), 2 segments."""
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(segments):
        n = rows_per_segment
        d = {"epoch": BASE_EPOCH + s * 100_000 + 5 * np.arange(n, dtype="int64"), "segment_id": np.full(n, s)}
        for c in RAW_COLUMNS:
            if c.startswith("cpu_"):
                d[c] = np.abs(0.5 + 0.2 * rng.standard_normal(n).cumsum() / 10 + 0.05 * rng.standard_normal(n))
            elif c.startswith("mem_"):
                d[c] = 1e9 * (1 + 0.001 * np.arange(n)) * (1 + 0.01 * rng.standard_normal(n))
            elif c.startswith(("net_in_", "net_out_")):
                d[c] = np.abs(1e5 * (1 + 0.3 * rng.standard_normal(n)))
            elif c.startswith("rps_"):
                d[c] = np.abs(5 + rng.standard_normal(n))
            elif c.startswith("err_"):
                d[c] = np.where(rng.random(n) < 0.15, rng.random(n), 0.0)
            else:                                                   # latences
                d[c] = np.abs(0.1 + 0.03 * rng.standard_normal(n))
        parts.append(pd.DataFrame(d))
    df = pd.concat(parts, ignore_index=True)
    for c in [c for c in RAW_COLUMNS if c.endswith("_image")]:       # service arrêté (signal « down »), lignes 30 à 44
        if c.startswith(("cpu_", "mem_", "net_in_", "net_out_")):
            df.loc[30:44, c] = np.nan
    for c in [c for c in RAW_COLUMNS if c.startswith("err_")]:       # erreurs « pas encore vues » : série absente
        df.loc[0:19, c] = np.nan
    df.loc[130:132, "rps_product"] = 0.0                              # charge nulle (division par zéro évitée)
    df.loc[100:104, "cpu_db"] = 0.0
    return df


def replay(df: pd.DataFrame, positions) -> float:
    """Écart maximal entre le calcul d'entraînement (segments entiers) et le calcul en direct (fenêtres de 13 lignes)."""
    offline, _ = build_features(df)
    worst = 0.0
    for i in positions:
        window = df.iloc[i - WINDOW_ROWS + 1:i + 1][["epoch"] + RAW_COLUMNS]
        live = window_features(window)
        assert list(live.index) == list(offline.columns)
        worst = max(worst, float(np.max(np.abs(live.to_numpy() - offline.loc[i].to_numpy()))))
    return worst


def positions_with_full_window(df: pd.DataFrame):
    """Lignes qui ont au moins 12 lignes précédentes dans leur segment (= une fenêtre complète)."""
    return np.flatnonzero((df.groupby("segment_id").cumcount() >= WINDOW_ROWS - 1).to_numpy())


# ----------------------------------------------------------------------------- 1. rejeu synthétique
def test_rejeu_synthetique_identique():
    df = make_frame()
    pos = positions_with_full_window(df)
    assert len(pos) == 2 * (80 - 12)
    assert replay(df, pos) < TOL


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rejeu_synthetique_autres_graines(seed):
    df = make_frame(seed=seed, rows_per_segment=40)
    assert replay(df, positions_with_full_window(df)) < TOL


def test_le_direct_ne_depend_pas_de_ce_qui_precede_la_fenetre():
    """Même fenêtre de 13 lignes, historique différent avant elle : mêmes features."""
    df = make_frame()
    w = df.iloc[60:73][["epoch"] + RAW_COLUMNS]
    a = window_features(w)
    df2 = df.copy()
    df2.loc[0:59, RAW_COLUMNS] = 999.0
    b = window_features(df2.iloc[60:73][["epoch"] + RAW_COLUMNS])
    assert np.array_equal(a.to_numpy(), b.to_numpy())


# ----------------------------------------------------------------------------- 2. rejeu du vrai dataset_v2
DATASET = ROOT / "data" / "processed" / "dataset_v2.parquet"


@pytest.mark.slow                      # environ 7 min : `pytest -m "not slow"` pour l'éviter
@pytest.mark.skipif(not DATASET.exists(), reason="dataset_v2 absent : lancer `dvc pull`")
def test_rejeu_dataset_v2_reel_identique():
    df = pd.read_parquet(DATASET).sort_values("epoch").reset_index(drop=True)
    pos = positions_with_full_window(df)
    assert len(pos) > 3000
    worst = replay(df, pos)
    print(f"\n{len(pos)} lignes rejouées x 85 features : écart maximal {worst:.3e}")
    assert worst < TOL


# ----------------------------------------------------------------------------- 3. faux Prometheus
class FakePrometheus:
    """Sert /api/v1/query_range à partir d'un tableau (noms bruts), comme Prometheus : séries absentes omises."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.set_index("epoch")
        self.extra, self.drop_prefix = [], ()
        self.by_expr = {expr: (name, label) for name, expr, label, _s, _d in METRICS}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                name, label = outer.by_expr[q["query"][0]]
                start, end, step = int(q["start"][0]), int(q["end"][0]), int(q["step"][0])
                result = []
                for raw_col, short in RAW_TO_SHORT.items():
                    if raw_col.partition("__")[0] != name or short.startswith(outer.drop_prefix):
                        continue
                    pts = [(t, outer.frame.at[t, short]) for t in range(start, end + 1, step) if t in outer.frame.index]
                    values = [[t, repr(float(v))] for t, v in pts if not np.isnan(v)]
                    if values:
                        result.append({"metric": {label: raw_col.partition("__")[2]}, "values": values})
                for raw_col in outer.extra:
                    if raw_col.partition("__")[0] == name:
                        result.append({"metric": {label: raw_col.partition("__")[2]},
                                       "values": [[t, "1.0"] for t in range(start, end + 1, step)]})
                body = json.dumps({"status": "success", "data": {"resultType": "matrix", "result": result}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def prom():
    df = make_frame()
    p = FakePrometheus(df[["epoch"] + RAW_COLUMNS])
    p.df = df
    yield p
    p.close()


def test_chaine_complete_requetes_colonnes_features(prom):
    end = int(prom.df.at[70, "epoch"])
    raw, unknown = fetch_raw_window(prom.url, end)
    expected = prom.df.iloc[70 - WINDOW_ROWS + 1:71][["epoch"] + RAW_COLUMNS].reset_index(drop=True)
    pd.testing.assert_frame_equal(raw, expected, check_exact=True)        # y compris les NaN aux mêmes endroits
    assert unknown == []
    offline, _ = build_features(prom.df)
    kept = list(offline.columns)[:60]
    res = compute_features(prom.url, kept, end_epoch=end)
    assert res.status == "ok" and list(res.features.index) == kept
    assert np.max(np.abs(res.features.to_numpy() - offline.loc[70, kept].to_numpy())) < TOL


def test_service_arrete_reste_nan_puis_down(prom):
    end = int(prom.df.at[40, "epoch"])                                    # image arrêté depuis la ligne 30
    res = compute_features(prom.url, ["down_image", "down_auth"], end_epoch=end)
    assert res.status == "ok" and res.features["down_image"] == 1.0 and res.features["down_auth"] == 0.0


def test_serie_inconnue_ignoree_et_signalee(prom):
    prom.extra = ["locust_rps__/nouvelle-page"]
    raw, unknown = fetch_raw_window(prom.url, int(prom.df.at[70, "epoch"]))
    assert unknown == ["locust_rps__/nouvelle-page"]
    assert list(raw.columns) == ["epoch"] + RAW_COLUMNS


def test_trou_de_mesure_locust_refuse(prom):
    prom.drop_prefix = ("rps_",)                                          # plus aucune mesure Locust
    res = compute_features(prom.url, ["dev_load"], end_epoch=int(prom.df.at[70, "epoch"]))
    assert res.status == "trou_de_mesure" and res.features is None


def test_prometheus_injoignable_ne_plante_pas():
    res = compute_features("http://127.0.0.1:9", ["dev_load"], end_epoch=BASE_EPOCH, timeout=1)
    assert res.status == "prometheus_indisponible" and res.features is None


# ----------------------------------------------------------------------------- 4. règles, requêtes et noms partagés
def test_fenetre_trop_courte_ou_non_contigue_refusee():
    df = make_frame()
    ok = df.iloc[60:73][["epoch"] + RAW_COLUMNS]
    assert window_problem(ok) is None
    assert "lignes" in window_problem(df.iloc[60:72][["epoch"] + RAW_COLUMNS])
    holes = ok.copy()
    holes.iloc[6, 0] += 5                                                 # une ligne décalée
    assert "contiguës" in window_problem(holes)
    with pytest.raises(ValueError):
        window_features(df.iloc[60:72][["epoch"] + RAW_COLUMNS])


def test_trou_de_mesure_conteneurs_refuse():
    df = make_frame()
    w = df.iloc[60:73][["epoch"] + RAW_COLUMNS].copy()
    w.loc[w.index[3], INFRA_COLUMNS] = np.nan                             # plus aucune mesure de conteneur à cette ligne
    assert "conteneur" in window_problem(w)
    w = df.iloc[60:73][["epoch"] + RAW_COLUMNS].copy()
    w.loc[w.index[3], LOCUST_COLUMNS] = np.nan
    assert "Locust" in window_problem(w)


def test_un_seul_service_arrete_n_est_pas_un_trou():
    """Comme dans le dataset : un service qui s'arrête (stop) est un signal, pas un trou de mesure."""
    df = make_frame()
    assert window_problem(df.iloc[32:45][["epoch"] + RAW_COLUMNS]) is None


def test_l_export_et_le_direct_partagent_les_memes_requetes():
    spec = importlib.util.spec_from_file_location("export_prometheus", ROOT / "scripts" / "export_prometheus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.METRICS is METRICS
    assert len(METRICS) == 8 and SVC in METRICS[0][1]


def test_colonnes_attendues_egales_a_celles_du_dataset():
    manifest = ROOT / "data" / "processed" / "dataset_v2.manifest.json"
    if not manifest.exists():
        pytest.skip("manifeste absent : lancer `dvc pull`")
    feats = json.loads(manifest.read_text(encoding="utf-8"))["colonnes"]["features"]
    assert sorted(feats) == sorted(RAW_COLUMNS) and len(RAW_COLUMNS) == 64
