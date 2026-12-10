"""Features EN DIRECT : mêmes mesures et même calcul que l'entraînement.

Principe : une feature n'utilise que la ligne courante et les 12 précédentes (src/features/baseline_features.py).
Il suffit donc de lire dans Prometheus les 13 dernières lignes (60 s d'historique + la ligne courante), avec
EXACTEMENT les mêmes requêtes que l'export (src/ingestion/prometheus_queries.py), de les renommer comme le
dataset (src/ingestion/schema.py) et d'appeler la MÊME fonction `build_features`.

Une ligne n'est calculée que si les 13 lignes sont propres : pas de trou de mesure (aucune mesure de conteneur
ou aucune mesure Locust), comme `dataset_v2` qui exclut les trous et les 60 s qui les suivent.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.baseline_features import BASE_ROWS, build_features
from src.ingestion.prometheus_queries import METRICS, STEP
from src.ingestion.schema import raw_to_short

WINDOW_ROWS = BASE_ROWS + 1          # 13 lignes = 60 s d'historique + la ligne courante
DEFAULT_LAG_S = 10                   # Prometheus scrape toutes les 5 s : on évite la ligne encore incomplète
RAW_TO_SHORT = raw_to_short()        # 64 colonnes attendues
RAW_COLUMNS = list(RAW_TO_SHORT.values())
INFRA_COLUMNS = [c for c in RAW_COLUMNS if c.startswith(("cpu_", "mem_"))]   # = cpu_cores__* et memory_*
LOCUST_COLUMNS = [c for c in RAW_COLUMNS if c.startswith("rps_")]           # = locust_rps__*


class PrometheusError(RuntimeError):
    """Prometheus injoignable ou requête refusée."""


@dataclass
class FeatureResult:
    epoch: int
    status: str                                 # "ok" | "trou_de_mesure" | "fenetre_invalide" | "prometheus_indisponible"
    reason: str = ""
    features: pd.Series | None = None           # les features demandées (ordre du modèle), seulement si status == "ok"
    unknown_series: list = field(default_factory=list)   # séries Prometheus ignorées car inconnues du dataset


# ----------------------------------------------------------------------------- lecture Prometheus
def _query_range(base_url: str, expr: str, start: int, end: int, timeout: float) -> list:
    full = base_url.rstrip("/") + "/api/v1/query_range?" + urllib.parse.urlencode(
        {"query": expr, "start": start, "end": end, "step": STEP})
    try:
        with urllib.request.urlopen(full, timeout=timeout) as r:
            d = json.load(r)
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise PrometheusError(f"Prometheus injoignable ({e})") from e
    if d.get("status") != "success":
        raise PrometheusError(f"Prometheus : {d.get('errorType')} {d.get('error')}")
    return d["data"]["result"]


def fetch_raw_window(base_url: str, end_epoch: int, rows: int = WINDOW_ROWS, timeout: float = 10.0):
    """Les `rows` dernières lignes (grille de 5 s) jusqu'à `end_epoch`, avec les colonnes et noms du dataset.

    Une série absente de Prometheus reste NaN (jamais inventée, jamais remplie), comme dans l'export.
    Retourne (DataFrame avec la colonne `epoch` + les 64 colonnes, liste des séries inconnues ignorées).
    """
    if end_epoch % STEP:
        raise ValueError("end_epoch doit être un multiple de 5 s (grille de l'export)")
    start = end_epoch - (rows - 1) * STEP
    grid = np.arange(start, end_epoch + 1, STEP, dtype="int64")
    cols = {c: np.full(len(grid), np.nan) for c in RAW_COLUMNS}
    unknown = []
    for name, expr, label, _selector, _desc in METRICS:
        for r in _query_range(base_url, expr, start, end_epoch, timeout):
            raw = f"{name}__{r['metric'].get(label, '')}"
            short = RAW_TO_SHORT.get(raw)
            if short is None:
                unknown.append(raw)
                continue
            for ts, v in r["values"]:
                i = int(round((float(ts) - start) / STEP))
                if 0 <= i < len(grid):
                    cols[short][i] = float(v)
    return pd.DataFrame({"epoch": grid, **cols}), unknown


# ----------------------------------------------------------------------------- règles et calcul
def window_problem(window: pd.DataFrame, rows: int = WINDOW_ROWS) -> str | None:
    """None si la fenêtre est exploitable ; sinon la raison (même règle que le dataset : pas de trou de mesure)."""
    if len(window) != rows:
        return f"{len(window)} lignes au lieu de {rows}"
    if not (np.diff(window["epoch"].to_numpy()) == STEP).all():
        return "lignes non contiguës (pas de 5 s)"
    if window[INFRA_COLUMNS].isna().all(axis=1).any():
        return "aucune mesure de conteneur sur au moins une ligne"
    if window[LOCUST_COLUMNS].isna().all(axis=1).any():
        return "aucune mesure Locust sur au moins une ligne"
    return None


def window_features(window: pd.DataFrame) -> pd.Series:
    """Les 85 features de la DERNIÈRE ligne d'une fenêtre de 13 lignes (appelle build_features, le code de l'entraînement)."""
    problem = window_problem(window)
    if problem:
        raise ValueError(problem)
    w = window.reset_index(drop=True).assign(segment_id=0)
    X, eligible = build_features(w)
    assert eligible[-1], "la dernière ligne doit avoir assez d'historique"
    return X.iloc[-1]


def recent_features(window: pd.DataFrame, n: int) -> pd.DataFrame:
    """Les features des `n` DERNIÈRES lignes d'une fenêtre de `WINDOW_ROWS + n - 1` lignes (un seul calcul).

    Chaque feature ne dépend que de sa ligne et des 12 précédentes : la ligne i d'une fenêtre plus longue a exactement
    les mêmes features que la dernière ligne de sa propre fenêtre de 13 lignes (vérifié par les tests).
    Sert à l'alarme (n lignes consécutives au-dessus du seuil).
    """
    rows = WINDOW_ROWS + n - 1
    problem = window_problem(window, rows)
    if problem:
        raise ValueError(problem)
    w = window.reset_index(drop=True).assign(segment_id=0)
    X, eligible = build_features(w)
    assert eligible[-n:].all(), "les n dernières lignes doivent avoir assez d'historique"
    return X.iloc[-n:]


def compute_features(base_url: str, kept: list, end_epoch: int | None = None, lag: int = DEFAULT_LAG_S,
                     timeout: float = 10.0) -> FeatureResult:
    """Features du modèle (`kept`, dans l'ordre) à `end_epoch` (défaut : maintenant - `lag`, arrondi à 5 s)."""
    if end_epoch is None:
        end_epoch = int(time.time()) - lag
        end_epoch -= end_epoch % STEP
    try:
        window, unknown = fetch_raw_window(base_url, end_epoch, timeout=timeout)
    except PrometheusError as e:
        return FeatureResult(end_epoch, "prometheus_indisponible", str(e))
    problem = window_problem(window)
    if problem:
        status = "trou_de_mesure" if "mesure" in problem else "fenetre_invalide"
        return FeatureResult(end_epoch, status, problem, None, unknown)
    return FeatureResult(end_epoch, "ok", "", window_features(window)[kept], unknown)
