"""Features causales de la baseline : SOURCE UNIQUE, utilisée à l'entraînement ET en direct.

Ne jamais recopier ce calcul ailleurs : l'écart entre les features d'entraînement et celles du service
en production (« training/serving skew ») fausse le modèle sans prévenir.

Chaque feature d'une ligne n'utilise que cette ligne et les 12 précédentes DU MÊME segment
(médiane des 60 s précédentes, pente sur 30 s) : une fenêtre de 13 lignes suffit donc à calculer
exactement la feature de la dernière ligne (voir src/features/live.py).
"""
import numpy as np
import pandas as pd

BASE_ROWS = 12      # médiane des 60 s précédentes
HIST_MIN = 6        # au moins 30 s d'historique dans le segment pour calculer une ligne
SLOPE_ROWS = 7      # pente sur 30 s
SERVICES = ["webui", "auth", "image", "persistence", "recommender", "db", "registry"]
PAGES = ["home", "login_page", "login", "logout", "profile", "category", "product", "cart_add", "checkout"]
LOAD = "rps_product"


def _base(g):
    return g.shift(1).rolling(BASE_ROWS, min_periods=HIST_MIN).median()


def _dev(g):
    return g / _base(g).replace(0, np.nan) - 1


_K = np.arange(SLOPE_ROWS) - (SLOPE_ROWS - 1) / 2
_DEN = (_K ** 2).sum()


def _slope(g):
    raw = g.rolling(SLOPE_ROWS, min_periods=SLOPE_ROWS).apply(lambda w: (_K * w).sum() / _DEN, raw=True)
    return raw / _base(g).replace(0, np.nan) * 12          # relatif, par minute (12 lignes = 1 min)


def build_features(df: pd.DataFrame):
    """Features causales par segment. N'utilise que des colonnes de mesures (jamais y_*, campagne, split)."""
    parts, seg = [], df["segment_id"].values
    cpu = [f"cpu_{s}" for s in SERVICES]; mem = [f"mem_{s}" for s in SERVICES]; net = [f"net_in_{s}" for s in SERVICES]
    lat50 = [f"lat50_{p}" for p in PAGES]; lat95 = [f"lat95_{p}" for p in PAGES]
    rps = [f"rps_{p}" for p in PAGES]; err = [f"err_{p}" for p in PAGES]
    for sid, g in df.groupby("segment_id", sort=False):
        out = {}
        load = g[LOAD].replace(0, np.nan)
        d = _dev(g[cpu + mem + net + lat50 + lat95 + [LOAD]])
        sl = _slope(g[cpu + mem + net + [LOAD]])
        for c in cpu + mem + net:
            out[f"dev_{c}"] = d[c]; out[f"slope_{c}"] = sl[c]
        for c in cpu + net:                                    # variation par requête (charge retirée)
            out[f"adj_{c}"] = _dev(g[[c]].div(load, axis=0))[c]
        out["dev_load"] = d[LOAD]; out["slope_load"] = sl[LOAD]
        for c in lat50 + lat95:
            out[f"dev_{c}"] = d[c]
        tot = g[rps].sum(axis=1).replace(0, np.nan)
        er = (g[err].fillna(0).sum(axis=1) / tot).fillna(0)    # série absente = aucune erreur vue = 0
        out["err_ratio"] = er; out["err_ratio_30s"] = er.rolling(SLOPE_ROWS, min_periods=1).mean()
        for s in SERVICES:
            out[f"down_{s}"] = (g[f"cpu_{s}"].isna() | g[f"mem_{s}"].isna() | g[f"net_in_{s}"].isna()).astype(float)
        o = pd.DataFrame(out, index=g.index)
        o["_hist"] = np.arange(len(g))
        parts.append(o)
    X = pd.concat(parts).loc[df.index]
    hist = X.pop("_hist")
    for c in X.columns:
        if not c.startswith(("down_", "err_")):
            X[c] = X[c].clip(-10, 10)                          # évite qu'une base minuscule fasse exploser une valeur
    X = X.fillna(0.0)                                          # aucune variation observable = 0
    return X, (hist >= HIST_MIN).values
