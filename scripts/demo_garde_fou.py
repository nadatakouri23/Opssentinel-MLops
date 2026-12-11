"""Démo du garde-fou : un FAUX LLM qui invente une valeur est refusé, un faux LLM honnête est accepté. Sans clé ni réseau.

    python scripts/demo_garde_fou.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.agent.agent import DiagnosticAgent
from src.agent.evalset import load_or_build
from src.agent.llm import FakeLLM

OUT_DIR = ROOT / "reports" / "agent"
DATASET = ROOT / "data" / "processed" / "dataset_v2.parquet"
INCIDENT = "d027e047"          # arrêt de webui (val)

cases, _ = load_or_build(DATASET, OUT_DIR / "evalset_cache.json")
case = next(c for c in cases if c.incident_id == INCIDENT)
facts = DiagnosticAgent(FakeLLM("{}")).diagnose(case.event, case.window).facts
ids = [f for f in facts if f.startswith("mesure.cpu_webui")]

honest = {"service": "webui", "type": "stop", "confiance": "haute",
          "preuves": [{"id": i, "valeur": facts[i]["valeur"]} for i in ids],
          "explication": "La mesure cpu_webui a disparu. Elle existait il y a une minute. Le service webui est donc arrêté."}
liar = {**honest, "preuves": [{"id": ids[0], "valeur": 0.97}, {"id": ids[1], "valeur": facts[ids[1]]["valeur"]}],
        "explication": "Le CPU de webui est à 97 %. Il a explosé. Le service webui est donc saturé."}

for title, answer in (("1) LLM honnête (cite les vraies valeurs)", honest), ("2) LLM qui INVENTE une valeur (0.97)", liar)):
    d = DiagnosticAgent(FakeLLM(answer)).diagnose(case.event, case.window)
    print("=" * 70, f"\n{title}")
    print("  faits fournis :", {i: facts[i]["valeur"] for i in ids})
    print("  réponse du LLM :", json.dumps(answer["preuves"], ensure_ascii=False))
    print("  ->", "ACCEPTÉE" if d.ok else "REFUSÉE", "| diagnostic final :", d.diagnostic["service"], "/", d.diagnostic["type"])
    for x in d.inventees:
        print("     invention détectée :", x)
