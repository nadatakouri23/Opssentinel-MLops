"""Vérification de la réponse du LLM : format, vocabulaire, et SURTOUT aucune valeur inventée.

Une valeur est « inventée » si elle n'est pas dans les faits fournis : une preuve avec un identifiant inconnu ou une valeur
différente, ou un nombre dans l'explication qui n'est la valeur d'aucun fait. Une réponse qui invente est refusée.
"""
import json
import re
from typing import Optional

SERVICES = ["webui", "auth", "image", "persistence", "recommender", "db", "registry"]
TYPES = ["stop", "pause", "cpu", "memory_leak", "spike"]
CONFIDENCES = ["haute", "moyenne", "faible"]
UNKNOWN = "inconnu"
MAX_EVIDENCE = 5
REL_TOL = 0.01              # 1 % d'écart relatif toléré pour retrouver un nombre dans les faits (écriture « 0,03 » pour 0.0301)

_ISO = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2})?Z?")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9.]*")
_NUM = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?")


def unknown_diagnostic(reasons: list) -> dict:
    return {"service": UNKNOWN, "type": UNKNOWN, "confiance": "faible", "preuves": [],
            "explication": "Les données fournies ne permettent pas de conclure. Le diagnostic est donc inconnu. Aucune valeur n'est citée.",
            "rejete": True, "raisons": reasons}


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(REL_TOL * max(abs(a), abs(b)), 1e-9)


def _value_matches(value, fact_value) -> bool:
    if fact_value is None or value is None:
        return value is None and fact_value is None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return _close(float(value), float(fact_value))


def numbers_in_text(text: str, fact_ids) -> list:
    """Nombres écrits dans un texte, hors identifiants de faits, noms et heures ISO."""
    t = _ISO.sub(" ", text)
    for fid in sorted(fact_ids, key=len, reverse=True):
        t = t.replace(fid, " ")
    t = _IDENT.sub(" ", t)
    return [float(m.replace(",", ".")) for m in _NUM.findall(t)]


def parse_json(raw: str) -> Optional[dict]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def sentence_count(text: str) -> int:
    return len([p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p])


def validate(raw: str, facts: dict) -> dict:
    """Retourne {"ok": bool, "diagnostic": dict, "problemes": [...], "inventees": [...], "avertissements": [...]}.

    Si ok est faux, `diagnostic` est le diagnostic « inconnu » (jamais la réponse douteuse).
    """
    problems, invented, warnings = [], [], []
    obj = parse_json(raw)
    if obj is None:
        return {"ok": False, "diagnostic": unknown_diagnostic(["réponse non JSON"]), "problemes": ["réponse non JSON"],
                "inventees": [], "avertissements": []}
    for k in ("service", "type", "confiance", "preuves", "explication"):
        if k not in obj:
            problems.append(f"champ manquant : {k}")
    if problems:
        return {"ok": False, "diagnostic": unknown_diagnostic(problems), "problemes": problems, "inventees": [], "avertissements": []}
    if obj["service"] not in SERVICES + [UNKNOWN]:
        problems.append(f"service hors liste : {obj['service']!r}")
    if obj["type"] not in TYPES + [UNKNOWN]:
        problems.append(f"type hors liste : {obj['type']!r}")
    if obj["confiance"] not in CONFIDENCES:
        problems.append(f"confiance hors liste : {obj['confiance']!r}")
    if not isinstance(obj["explication"], str) or not obj["explication"].strip():
        problems.append("explication vide")
    preuves = obj["preuves"]
    if not isinstance(preuves, list) or len(preuves) > MAX_EVIDENCE:
        problems.append(f"preuves : une liste de {MAX_EVIDENCE} au plus")
        preuves = []
    for p in preuves:
        pid = p.get("id") if isinstance(p, dict) else None
        if pid not in facts:
            invented.append(f"preuve inconnue : {pid!r}")
        elif not _value_matches(p.get("valeur"), facts[pid]["valeur"]):
            invented.append(f"valeur inventée pour {pid} : {p.get('valeur')!r} au lieu de {facts[pid]['valeur']!r}")
    if isinstance(obj["explication"], str):
        values = [f["valeur"] for f in facts.values() if f["valeur"] is not None]
        for x in numbers_in_text(obj["explication"], facts):
            if not any(_close(x, v) for v in values):
                invented.append(f"nombre de l'explication absent des faits : {x:g}")
        if sentence_count(obj["explication"]) != 3:
            warnings.append(f"l'explication compte {sentence_count(obj['explication'])} phrases au lieu de 3")
    if obj["type"] in TYPES and not preuves and not invented:
        problems.append("un type de panne est annoncé sans aucune preuve")
    if problems or invented:
        return {"ok": False, "diagnostic": unknown_diagnostic(problems + invented), "problemes": problems,
                "inventees": invented, "avertissements": warnings}
    diag = {"service": obj["service"], "type": obj["type"], "confiance": obj["confiance"],
            "preuves": [{"id": p["id"], "valeur": p["valeur"]} for p in preuves], "explication": obj["explication"].strip(),
            "rejete": False, "raisons": []}
    return {"ok": True, "diagnostic": diag, "problemes": [], "inventees": [], "avertissements": warnings}
