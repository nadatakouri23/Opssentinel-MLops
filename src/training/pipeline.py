"""Cœur du pipeline ML : préparation des données, candidats (régression logistique, forêt), règles de décision.

Rien ici ne lit `test` ni la session externe, et rien n'est promu : ce module apprend, mesure et décide
(« éligible » ou non). Les features, la déduplication, le choix du seuil et l'évaluation sont CEUX de
scripts/train_baseline.py (source unique), chargés tels quels.
"""
import importlib.util
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
SEED = 20261207                                   # graine du run officiel (identique à register_models.py)
LR_GRID = [0.01, 0.1, 1.0, 10.0]
RF_GRID = [1, 5, 20]

# Règles de décision (validées pour la partie 5). Ce sont des constantes visibles, jamais modifiées en douce.
MIN_PR_AUC_GAIN = 0.01             # PR-AUC du challenger >= PR-AUC du champion + 0,01 (sur val)
SCENARIO_MIN_DETECTED = 10 / 12    # au moins 10 incidents détectés sur 12 (même proportion si le nombre change)
SCENARIO_MAX_FALSE_ALARMS_H = 6.0  # au plus 6 fausses alarmes par heure de fonctionnement normal
# Reproductibilité de la régression logistique : le champion doit être retrouvé quasi à l'identique.
REPRO_THRESHOLD_TOL = 1e-6
REPRO_PR_AUC_TOL = 1e-4            # la PR-AUC du registre est notée avec 4 décimales


def load_baseline():
    """scripts/train_baseline.py chargé comme module (features, dedupe, pick_threshold, evaluate)."""
    if "train_baseline" in sys.modules:
        return sys.modules["train_baseline"]
    spec = importlib.util.spec_from_file_location("train_baseline", ROOT / "scripts" / "train_baseline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_baseline"] = mod
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Prepared:
    D: pd.DataFrame            # lignes éligibles (>= 30 s d'historique dans leur segment)
    X: pd.DataFrame            # toutes les features calculées, mêmes lignes
    kept: list                 # features gardées après suppression des doublons (calculé sur train)
    tr: np.ndarray
    va: np.ndarray
    y: np.ndarray


def prepare(df: pd.DataFrame) -> Prepared:
    tb = load_baseline()
    df = df.sort_values("epoch").reset_index(drop=True)
    X_all, elig = tb.build_features(df)
    D, X = df[elig].reset_index(drop=True), X_all[elig].reset_index(drop=True)
    tr, va = (D.split == "train").values, (D.split == "val").values
    kept, _ = tb.dedupe(X[tr], tb.priority_order(list(X.columns)))
    return Prepared(D=D, X=X, kept=kept, tr=tr, va=va, y=D.y_anomaly.values)


@dataclass
class Candidate:
    name: str                  # regression_logistique | random_forest
    algo: str
    score_kind: str
    pipe: Pipeline
    params: dict
    thr: float
    val: dict                  # métriques de val (pr_auc, fausses_alarmes_par_heure, detectes, incidents, ...)
    grid: dict = field(default_factory=dict)       # PR-AUC val de chaque réglage essayé


def _score(pipe, kind, X):
    return pipe.decision_function(X) if kind == "decision_function" else pipe.predict_proba(X)[:, 1]


def val_summary(D_val, scores, thr, name="modele"):
    """PR-AUC, fausses alarmes par heure et incidents détectés d'un modèle sur val (même code que l'entraînement)."""
    tb = load_baseline()
    res, inc = tb.evaluate(name, D_val, scores, thr)
    return {**res["row"], "fausses_alarmes_par_heure": float(res["fausses_alarmes_par_heure"]),
            "detectes": int(inc["detecte"].sum()), "incidents": int(len(inc)), "seuil": float(thr)}


def train_candidates(p: Prepared, seed: int = SEED) -> dict:
    """Entraîne les deux modèles ; hyperparamètres et seuil choisis sur val, comme train_baseline.py."""
    tb = load_baseline()
    Xk, tr, va, y = p.X[p.kept], p.tr, p.va, p.y
    out = {}
    specs = {
        "regression_logistique": ("LogisticRegression", "decision_function", [
            ({"C": C, "class_weight": "balanced", "max_iter": 5000},
             Pipeline([("normalisation", StandardScaler()),
                       ("modele", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed))]))
            for C in LR_GRID]),
        "random_forest": ("RandomForestClassifier", "predict_proba[:, 1]", [
            ({"n_estimators": 300, "min_samples_leaf": leaf, "class_weight": "balanced_subsample"},
             Pipeline([("modele", RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf,
                                                         class_weight="balanced_subsample", random_state=seed,
                                                         n_jobs=-1))]))
            for leaf in RF_GRID]),
    }
    for name, (algo, kind, options) in specs.items():
        best, grid = None, {}
        for params, pipe in options:
            pipe.fit(Xk[tr], y[tr])
            s = _score(pipe, kind, Xk)
            ap = float(average_precision_score(y[va], s[va]))
            grid[str({k: v for k, v in params.items() if k in ("C", "min_samples_leaf")})] = round(ap, 6)
            if best is None or ap > best[0]:
                best = (ap, params, pipe, s)
        _, params, pipe, s = best
        thr = tb.pick_threshold(y[va], s[va])
        out[name] = Candidate(name=name, algo=algo, score_kind=kind, pipe=pipe, params=params, thr=thr,
                              val=val_summary(p.D[va], s[va], thr, name), grid=grid)
    return out


def model_config(c: Candidate, kept: list) -> dict:
    """Métadonnées enregistrées avec le modèle (lues par l'API : features, seuil, type de score, règle d'alarme)."""
    tb = load_baseline()
    return {"features": list(kept), "seuil": float(c.thr), "score": c.score_kind, "alarme_k_lignes": tb.K_ALARM,
            "pas_s": tb.STEP, "algorithme": c.algo, "parametres": c.params}


def best_candidate(cands: dict) -> Candidate:
    """Le challenger = le candidat à la plus haute PR-AUC sur val (choix fait sur val, jamais sur test)."""
    return max(cands.values(), key=lambda c: c.val["pr_auc"])


# ---------------------------------------------------------------------------- reproductibilité
def check_reproducibility(lr: Candidate, kept: list, champion_config: dict, champion_pr_auc: float,
                          same_dataset: bool) -> dict:
    """La régression logistique réentraînée doit retrouver le champion (même jeu de données).

    Si le champion n'est pas une régression logistique apprise sur ce jeu de données, la comparaison n'a pas de
    sens : on le dit et on ne bloque pas. Sinon, tout écart (features, seuil, PR-AUC de val) est une erreur : quelque chose a changé
    (bibliothèque, graine, code, données) et le pipeline refuse de continuer.
    """
    if not same_dataset:
        return {"ok": True, "applicable": False,
                "detail": "le champion n'est pas une régression logistique apprise sur ce même jeu de données : "
                          "reproductibilité non applicable"}
    problems = []
    if list(champion_config["features"]) != list(kept):
        problems.append("la liste des features diffère de celle du champion")
    d_thr = abs(float(champion_config["seuil"]) - lr.thr)
    if d_thr > REPRO_THRESHOLD_TOL:
        problems.append(f"seuil {lr.thr:+.8f} au lieu de {float(champion_config['seuil']):+.8f} (écart {d_thr:.2e}, "
                        f"tolérance {REPRO_THRESHOLD_TOL:.0e})")
    d_ap = abs(champion_pr_auc - lr.val["pr_auc"])
    if d_ap > REPRO_PR_AUC_TOL:
        problems.append(f"PR-AUC de val {lr.val['pr_auc']:.4f} au lieu de {champion_pr_auc:.4f} (écart {d_ap:.2e}, "
                        f"tolérance {REPRO_PR_AUC_TOL:.0e})")
    return {"ok": not problems, "applicable": True,
            "detail": "; ".join(problems) if problems else
            f"régression logistique retrouvée : seuil à {d_thr:.1e} près, PR-AUC de val à {d_ap:.1e} près"}


# ---------------------------------------------------------------------------- décision
def min_detected(n_incidents: int) -> int:
    return math.ceil(SCENARIO_MIN_DETECTED * n_incidents - 1e-9)


def decide(champion: dict, challenger: dict, api_compatible: bool, api_detail: str = "") -> dict:
    """Les 4 conditions de promotion. `champion` et `challenger` : sorties de `val_summary` sur le MÊME val."""
    need_det = min_detected(challenger["incidents"])
    conditions = [
        {"nom": f"PR-AUC de val >= celle du champion + {MIN_PR_AUC_GAIN}",
         "ok": challenger["pr_auc"] >= champion["pr_auc"] + MIN_PR_AUC_GAIN - 1e-12,
         "detail": f"challenger {challenger['pr_auc']:.4f}, champion {champion['pr_auc']:.4f} "
                   f"(il faut au moins {champion['pr_auc'] + MIN_PR_AUC_GAIN:.4f})"},
        {"nom": "fausses alarmes par heure <= celles du champion",
         "ok": challenger["fausses_alarmes_par_heure"] <= champion["fausses_alarmes_par_heure"] + 1e-12,
         "detail": f"challenger {challenger['fausses_alarmes_par_heure']:.2f} /h, "
                   f"champion {champion['fausses_alarmes_par_heure']:.2f} /h"},
        {"nom": f"test de scénario : au moins {need_det} incidents détectés sur {challenger['incidents']} "
                f"et au plus {SCENARIO_MAX_FALSE_ALARMS_H:g} fausses alarmes par heure",
         "ok": challenger["detectes"] >= need_det and challenger["fausses_alarmes_par_heure"] <= SCENARIO_MAX_FALSE_ALARMS_H,
         "detail": f"{challenger['detectes']}/{challenger['incidents']} détectés, "
                   f"{challenger['fausses_alarmes_par_heure']:.2f} fausses alarmes/h"},
        {"nom": "compatible avec l'API (configuration valide, rechargement identique, scores finis)",
         "ok": bool(api_compatible), "detail": api_detail},
    ]
    eligible = all(c["ok"] for c in conditions)
    return {"eligible": eligible, "conditions": conditions,
            "verdict": "ELIGIBLE : le challenger peut être proposé à la promotion" if eligible
            else "NON ELIGIBLE : " + " | ".join(c["nom"] for c in conditions if not c["ok"])}
