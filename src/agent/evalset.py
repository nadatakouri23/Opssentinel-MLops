"""Jeu d'évaluation : les incidents étiquetés de val et de test de dataset_v2 (JAMAIS la session externe).

Pour chaque incident, on reconstitue l'événement d'alarme comme l'API l'aurait écrit : on rejoue le modèle de référence
(régression logistique entraînée par le pipeline, mêmes données, mêmes règles) et on prend le premier instant où l'alarme se
déclenche (k lignes de suite au-dessus du seuil). Les mesures autour de cet instant viennent du dataset (les mêmes que
Prometheus aurait données). Un incident sans alarme n'a pas d'événement : il est compté à part, il ne fausse pas le tableau.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from src.agent.validate import SERVICES, UNKNOWN
from src.features.live import RAW_COLUMNS, WINDOW_ROWS

ALLOWED_SPLITS = ("val", "test")        # jamais « test_externe », jamais train, jamais une session demo-


@dataclass
class EvalCase:
    incident_id: str
    split: str
    truth_service: str          # "inconnu" pour un spike (pas de service précis)
    truth_type: str
    event: dict
    window: pd.DataFrame


def truth_service(y_service) -> str:
    return y_service if isinstance(y_service, str) and y_service in SERVICES else UNKNOWN


def build_event(epoch: int, score: float, thr: float, k: int, contributions: Optional[list]) -> dict:
    from src.serving.journal import iso_utc
    return {"evenement": "alarme_debut", "heure_utc": iso_utc(epoch), "epoch": epoch, "score": float(score), "seuil": float(thr),
            "k_alarme": k, "contributions": contributions, "explication": "contributions de la régression logistique"}


def first_alarm_index(scores: np.ndarray, thr: float, k: int) -> Optional[int]:
    """Premier indice où `k` lignes consécutives sont au-dessus du seuil (indice de la k-ième ligne)."""
    run = 0
    for i, s in enumerate(scores):
        run = run + 1 if s > thr else 0
        if run >= k:
            return i
    return None


def build_eval_cases(df: pd.DataFrame, splits=ALLOWED_SPLITS) -> tuple:
    """Retourne (cas, incidents_sans_alarme). Entraîne la régression logistique du pipeline (quelques secondes)."""
    if any(s not in ALLOWED_SPLITS for s in splits):
        raise ValueError(f"splits autorisés : {ALLOWED_SPLITS} seulement")
    from src.serving.model import LoadedModel
    from src.training.pipeline import load_baseline, prepare
    p = prepare(df)
    lr = _train_logistic(p)
    tb = load_baseline()
    model = LoadedModel(pipe=lr.pipe, features=list(p.kept), seuil=lr.thr, score_kind=lr.score_kind, k_alarme=tb.K_ALARM,
                        version="eval", alias="eval", algorithme=lr.algo)
    Xk = p.X[p.kept]
    scores = lr.pipe.decision_function(Xk)
    raw = df.sort_values("epoch").reset_index(drop=True)
    cases, missed = [], []
    D = p.D
    for inc_id, g in D[D.split.isin(splits) & D.y_incident_id.notna() & (D.y_incident_id != "")].groupby("y_incident_id"):
        idx = g.index.to_numpy()
        i = first_alarm_index(scores[idx], lr.thr, tb.K_ALARM)
        if i is None:
            missed.append(inc_id)
            continue
        row = idx[i]
        seg, epoch = D.loc[row, "segment_id"], int(D.loc[row, "epoch"])
        contrib = model.expliquer(Xk.iloc[row])["contributions"]
        win = raw[(raw.segment_id == seg) & (raw.epoch <= epoch) & (raw.epoch > epoch - 5 * (WINDOW_ROWS + 1))]
        win = win[["epoch"] + RAW_COLUMNS].reset_index(drop=True)
        cases.append(EvalCase(str(inc_id), str(g.split.iloc[0]), truth_service(g.y_service.iloc[0]), str(g.y_type.iloc[0]),
                              build_event(epoch, scores[row], lr.thr, tb.K_ALARM, contrib), win))
    return cases, missed



def _train_logistic(p):
    """La régression logistique du pipeline SEULE (même grille, même sélection sur val que train_candidates ; sans la forêt, plus rapide)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from src.training.pipeline import LR_GRID, SEED, Candidate, load_baseline
    tb = load_baseline()
    Xk, tr, va, y = p.X[p.kept], p.tr, p.va, p.y
    best = None
    for C in LR_GRID:
        pipe = Pipeline([("normalisation", StandardScaler()),
                         ("modele", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=SEED))])
        pipe.fit(Xk[tr], y[tr])
        ap = float(average_precision_score(y[va], pipe.decision_function(Xk)[va]))
        if best is None or ap > best[0]:
            best = (ap, C, pipe)
    _, C, pipe = best
    thr = tb.pick_threshold(y[va], pipe.decision_function(Xk)[va])
    return Candidate(name="regression_logistique", algo="LogisticRegression", score_kind="decision_function", pipe=pipe,
                     params={"C": C}, thr=thr, val={})


# ------------------------------------------------------------------ cache (pour une démo en quelques secondes)
def save_cases(cases: list, missed: list, path, dataset_path) -> None:
    import json
    from pathlib import Path
    ds = Path(dataset_path)
    payload = {"dataset": {"taille": ds.stat().st_size, "mtime": int(ds.stat().st_mtime)}, "sans_alarme": missed,
               "cas": [{"incident_id": c.incident_id, "split": c.split, "truth_service": c.truth_service,
                        "truth_type": c.truth_type, "event": c.event, "window": json.loads(c.window.to_json(orient="split"))}
                       for c in cases]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_cases(path, dataset_path):
    """(cas, sans_alarme) depuis le cache, ou None s'il manque ou si le dataset a changé."""
    import json
    from pathlib import Path
    if not Path(path).is_file():
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    ds = Path(dataset_path)
    if d["dataset"] != {"taille": ds.stat().st_size, "mtime": int(ds.stat().st_mtime)}:
        return None
    cases = [EvalCase(c["incident_id"], c["split"], c["truth_service"], c["truth_type"], c["event"],
                      pd.DataFrame(**c["window"])) for c in d["cas"]]
    return cases, d["sans_alarme"]


def load_or_build(dataset_path, cache_path, splits=ALLOWED_SPLITS):
    cached = load_cases(cache_path, dataset_path) if tuple(splits) == ALLOWED_SPLITS else None
    if cached:
        return cached
    cases, missed = build_eval_cases(pd.read_parquet(dataset_path), splits)
    if tuple(splits) == ALLOWED_SPLITS:
        save_cases(cases, missed, cache_path, dataset_path)
    return cases, missed
