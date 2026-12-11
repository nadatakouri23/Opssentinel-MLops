"""Transforme une alarme + des mesures en FAITS numérotés : la seule matière que le LLM voit, et la seule citable.

Tout nombre est calculé ici, par du code (jamais par le LLM). Une mesure devenue absente est un fait (valeur None).
"""
import math
from typing import Optional

import pandas as pd

MAX_MEASURES = 14           # nombre de mesures gardées dans les faits (les plus changées)
MIN_CHANGE = 0.30           # changement relatif symétrique minimal pour qu'une mesure soit retenue (0 = identique, 1 = disparue)
BEFORE_S = 60               # on compare la mesure à l'alarme et celle d'il y a 60 s


def r4(v: float) -> float:
    """4 chiffres significatifs : les faits sont déjà arrondis, le LLM n'a rien à arrondir."""
    return float(f"{v:.4g}")


def _val(v) -> Optional[float]:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v) else r4(float(v))


def change_score(before, now) -> float:
    """0 = inchangé ... 1 = disparu/apparu ; symétrique, robuste aux petites valeurs (pas de division par ~0)."""
    b, n = _val(before), _val(now)
    if (b is None) != (n is None):
        return 1.0
    if b is None:
        return 0.0
    return abs(n - b) / (abs(n) + abs(b) + 1e-12)


def build_facts(event: dict, window: pd.DataFrame, max_measures: int = MAX_MEASURES) -> dict:
    """`event` au format de GET /alarmes ; `window` = lignes brutes (colonne `epoch` + mesures), la dernière = l'alarme.

    Retourne {id: {"description": str, "valeur": float | None}}.
    """
    facts = {}
    for key, desc in (("score", "score du modèle à l'alarme"), ("seuil", "seuil d'alarme du modèle")):
        if event.get(key) is not None:
            facts[f"alarme.{key}"] = {"description": desc, "valeur": _val(event[key])}
    for c in event.get("contributions") or []:
        f = c["feature"]
        facts[f"contribution.{f}"] = {"description": f"contribution de la feature {f} au score (positive = pousse vers l'alarme)",
                                      "valeur": _val(c["contribution"])}
        facts[f"valeur_normalisee.{f}"] = {"description": f"valeur normalisée de la feature {f} (écarts-types par rapport à l'entraînement)",
                                           "valeur": _val(c["valeur_normalisee"])}
    if window is not None and len(window) >= 2:
        w = window.sort_values("epoch").reset_index(drop=True)
        now_row = w.iloc[-1]
        target = int(now_row["epoch"]) - BEFORE_S
        before = w[w["epoch"] <= target]
        before_row = before.iloc[-1] if len(before) else w.iloc[0]
        cols = [c for c in w.columns if c != "epoch"]
        ranked = sorted(((change_score(before_row[c], now_row[c]), c) for c in cols), reverse=True)
        for score, c in ranked[:max_measures]:
            if score < MIN_CHANGE:
                break
            facts[f"mesure.{c}.maintenant"] = {"description": f"mesure {c} à l'alarme (None = la mesure n'existe plus)",
                                               "valeur": _val(now_row[c])}
            facts[f"mesure.{c}.il_y_a_60s"] = {"description": f"mesure {c} environ 60 s avant l'alarme",
                                               "valeur": _val(before_row[c])}
    return facts


def render_facts(facts: dict) -> str:
    return "\n".join(f"- {fid} | {f['description']} | valeur = {'null' if f['valeur'] is None else f['valeur']}"
                     for fid, f in facts.items())


def render_user_message(event: dict, facts: dict) -> str:
    when = event.get("heure_utc", "inconnue")
    return (f"Alarme déclenchée à {when} (heure UTC, ne la cite pas dans l'explication).\n"
            f"FAITS disponibles :\n{render_facts(facts)}\n\nDonne le diagnostic au format JSON demandé.")
