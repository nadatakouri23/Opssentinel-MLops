"""Données de la détection de dérive : référence, données récentes, exclusion des alarmes, seuil. Sans Evidently.

Référence = lignes NORMALES du TRAIN de dataset_v2. Données récentes = features calculées en direct avec le code de
l'entraînement (src/features), sur les 60 dernières minutes, en écartant les périodes d'alarme (sinon une panne passerait
pour de la dérive). Rien ici ne lit `test_externe` ni une session de démonstration.
"""
import math
import time
from typing import Optional

import numpy as np
import pandas as pd

from src.features.baseline_features import HIST_MIN, build_features
from src.features.live import INFRA_COLUMNS, LOCUST_COLUMNS, fetch_raw_window
from src.ingestion.prometheus_queries import STEP

SHARE_THRESHOLD = 0.30        # seuil du cours : 30 % des features en dérive
# Test par feature : distance de Wasserstein normalisée (écart des distributions, en écarts-types de la référence).
# Le réglage par défaut d'Evidently (0,10, ou Kolmogorov-Smirnov) classe 63 % des features en dérive sur des lignes NORMALES de
# validation comparées à la référence d'entraînement : l'alerte serait toujours allumée. 0,25 donne 3 % (au pire 5 % sur 240 lignes) et
# détecte un décalage d'un quart d'écart-type. Choisi sur train-normal contre val-normal seulement (scripts/calibrate_drift.py).
FEATURE_METHOD = "wasserstein"
FEATURE_DISTANCE = 0.25
WINDOW_MINUTES = 60           # fenêtre récente
MIN_ROWS = 200                # en dessous, pas de calcul (une part de dérive sur trop peu de lignes ne dirait rien)
GAP_MARGIN_ROWS = 12          # 60 s écartées après un trou de mesure, comme dataset_v2 (`apres_trou_s`)
ALARM_MARGIN_S = 120          # on écarte aussi 2 min après la fin d'une alarme
HISTORY_ROWS = 12             # lignes d'historique nécessaires avant la première ligne utile


def min_drifted_features(n_features: int, share: float = SHARE_THRESHOLD) -> int:
    """Nombre minimal de features en dérive pour atteindre le seuil : 19 pour 63 features à 30 % (18/63 = 28,6 % : non)."""
    return math.ceil(share * n_features - 1e-9)


def live_feature_rows(raw: pd.DataFrame, features: list) -> pd.DataFrame:
    """Features (dans l'ordre `features`) des lignes utilisables d'une fenêtre brute, plus la colonne `epoch`.

    Même règle que le dataset : une ligne est « propre » si elle a des mesures de conteneur ET des mesures Locust ; les suites
    de lignes propres sont des segments ; on écarte les 60 s qui suivent un trou ; les features sont calculées par segment
    avec `build_features` (le code de l'entraînement) et on garde les lignes ayant assez d'historique.
    """
    clean = ~(raw[INFRA_COLUMNS].isna().all(axis=1) | raw[LOCUST_COLUMNS].isna().all(axis=1))
    run = (clean != clean.shift()).cumsum()
    parts = []
    for _, g in raw[clean].groupby(run[clean]):
        g = g.iloc[GAP_MARGIN_ROWS:]
        if len(g) <= HIST_MIN:
            continue
        X, eligible = build_features(g.reset_index(drop=True).assign(segment_id=0))
        X = X.loc[eligible, features].copy()
        X["epoch"] = g["epoch"].to_numpy()[eligible]
        parts.append(X)
    if not parts:
        return pd.DataFrame(columns=["epoch", *features])
    out = pd.concat(parts, ignore_index=True)
    return out[["epoch", *features]]


def fetch_current_rows(prometheus_url: str, features: list, now: Optional[float] = None, lag_s: int = 10,
                       minutes: int = WINDOW_MINUTES, timeout: float = 60.0) -> pd.DataFrame:
    """Features des `minutes` dernières minutes (jusqu'à maintenant - `lag_s`), lues dans Prometheus."""
    now = time.time() if now is None else now
    end = int(now) - lag_s
    end -= end % STEP
    rows = minutes * 60 // STEP + HISTORY_ROWS
    raw, _ = fetch_raw_window(prometheus_url, end, rows=rows, timeout=timeout)
    return live_feature_rows(raw, features)


def alarm_intervals(events: list, margin_s: int = ALARM_MARGIN_S, now: Optional[float] = None) -> list:
    """Périodes d'alarme [début, fin + marge] d'après le journal des alarmes (`GET /alarmes`).

    Une alarme encore active dure jusqu'à maintenant ; une fin sans début (début sorti du tampon de 50 événements ou avant le
    démarrage de l'API) commence au début des temps : on écarte plus, jamais moins.
    """
    now = time.time() if now is None else now
    out, start = [], None
    for e in sorted(events, key=lambda e: e["epoch"]):
        if e["evenement"] == "alarme_debut":
            start = e["epoch"] if start is None else start
        elif e["evenement"] == "alarme_fin":
            out.append((-math.inf if start is None else start, e["epoch"] + margin_s))
            start = None
    if start is not None:
        out.append((start, now + margin_s))
    return out


def exclude_alarm_periods(rows: pd.DataFrame, events: list, margin_s: int = ALARM_MARGIN_S, now: Optional[float] = None) -> pd.DataFrame:
    """Les lignes hors de toute période d'alarme."""
    keep = np.ones(len(rows), dtype=bool)
    for a, b in alarm_intervals(events, margin_s, now):
        keep &= ~((rows["epoch"].to_numpy() >= a) & (rows["epoch"].to_numpy() <= b))
    return rows[keep].reset_index(drop=True)
