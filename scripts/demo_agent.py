"""Démo : l'agent diagnostique un incident connu (ou la dernière alarme en direct) et affiche le résultat lisiblement.

    python scripts/demo_agent.py                            # incident connu (val), LLM Claude si la clé est dans .env, sinon règles
    python scripts/demo_agent.py --incident d027e047        # un incident précis (voir la liste avec --list)
    python scripts/demo_agent.py --provider rules           # sans LLM, sans réseau
    python scripts/demo_agent.py --live                     # dernière alarme de GET /alarmes + mesures Prometheus (lecture seule)

Rien n'est modifié : ni l'API, ni Prometheus, ni les conteneurs.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import os

from src.agent.agent import DiagnosticAgent
from src.agent.evalset import load_or_build
from src.agent.llm import load_env_file, make_llm
from src.agent.tracing import Tracer

DATASET = ROOT / "data" / "processed" / "dataset_v2.parquet"
OUT_DIR = ROOT / "reports" / "agent"
DEFAULT_INCIDENT = "d027e047"          # un arrêt (stop) du service webui, dans val


def latest_alarm_start(events: list):
    """Le dernier événement `alarme_debut` du journal (liste de GET /alarmes), ou None."""
    starts = [e for e in events if e.get("evenement") == "alarme_debut"]
    return max(starts, key=lambda e: e["epoch"]) if starts else None


def live_case(api: str, prometheus: str):
    from src.features.live import fetch_raw_window
    with urllib.request.urlopen(api.rstrip("/") + "/alarmes", timeout=10) as r:
        events = json.load(r)["evenements"]
    event = latest_alarm_start(events)
    if event is None:
        raise SystemExit("Aucune alarme dans le journal de l'API : rien à diagnostiquer pour l'instant.")
    end = int(event["epoch"]) - int(event["epoch"]) % 5
    window, _ = fetch_raw_window(prometheus, end, rows=14)
    return event, window


def show(case_title: str, truth: str, d, llm) -> None:
    dg = d.diagnostic
    print("=" * 70)
    print(f"Alarme : {case_title}")
    print(f"Fournisseur : {llm.provider} ({getattr(llm, 'model', '?')}) — prompt {d.trace['attributs']['prompt_version']} "
          f"({d.trace['attributs']['prompt_sha256']})")
    print("-" * 70)
    if not d.ok:
        print("[RÉPONSE REFUSÉE] la réponse du LLM n'a pas passé la vérification -> diagnostic « inconnu » :")
        for p in d.problemes + d.inventees:
            print("   -", p)
    print(f"Service suspect : {dg['service']}")
    print(f"Type de panne   : {dg['type']}")
    print(f"Confiance       : {dg['confiance']}")
    print("Preuves citées  :")
    for p in dg["preuves"] or []:
        print(f"   - {p['id']} = {p['valeur']}")
    if not dg["preuves"]:
        print("   (aucune)")
    print(f"Explication     : {dg['explication']}")
    for w in d.avertissements:
        print(f"[avertissement] {w}")
    a = d.trace["attributs"]
    print("-" * 70)
    print(f"Trace : {d.trace['duree_s']} s | tokens {a.get('tokens_entree', 0)}+{a.get('tokens_sortie', 0)} | "
          f"coût estimé {a.get('cout_estime_usd', 0)} $ | valeurs inventées détectées : {len(d.inventees)}")
    if truth:
        print(f"Vérité (étiquette) : {truth}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--incident", default=DEFAULT_INCIDENT)
    ap.add_argument("--list", action="store_true", help="lister les incidents disponibles")
    ap.add_argument("--provider", choices=["rules", "anthropic", "gemini", "ollama"], default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--mlflow", action="store_true", help="envoyer aussi la trace à MLflow (MLFLOW_TRACKING_URI)")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--prometheus", default="http://localhost:9090")
    args = ap.parse_args(argv)
    load_env_file()
    provider = args.provider or ("anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "gemini" if os.environ.get("GEMINI_API_KEY") else "rules")
    if provider == "rules" and args.provider is None:
        print("(pas de clé ANTHROPIC_API_KEY ni GEMINI_API_KEY dans .env : on utilise les règles sans LLM ; voir docs/agent.md)")

    if args.live:
        event, window = live_case(args.api, args.prometheus)
        title, truth = f"{event['heure_utc']} (en direct)", ""
        tags = {"usage": "direct"}
    else:
        cases, _ = load_or_build(DATASET, OUT_DIR / "evalset_cache.json")
        if args.list:
            for c in cases:
                print(f"{c.incident_id}  {c.split:<5} {c.truth_type:<12} {c.truth_service}")
            return 0
        match = [c for c in cases if c.incident_id == args.incident]
        if not match:
            print(f"Incident inconnu : {args.incident} (voir --list)")
            return 2
        c = match[0]
        event, window = c.event, c.window
        title, truth = f"{c.incident_id} ({c.split}), {event['heure_utc']}", f"{c.truth_type} sur {c.truth_service}"
        tags = {"incident": c.incident_id, "usage": "demo"}

    llm = make_llm(provider, args.model)
    tracer = Tracer(trace_file=OUT_DIR / "traces.jsonl", mlflow_enabled=args.mlflow)
    d = DiagnosticAgent(llm, tracer=tracer).diagnose(event, window, tags=tags)
    tracer.flush()
    show(title, truth, d, llm)
    for e in tracer.errors:
        print("traçage :", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
