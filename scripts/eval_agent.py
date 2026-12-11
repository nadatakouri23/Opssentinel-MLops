"""Évalue l'agent de diagnostic sur les incidents étiquetés de val et de test (dataset_v2) — jamais la session externe.

    python scripts/eval_agent.py --provider rules                     # sans LLM (plancher de comparaison), hors ligne
    python scripts/eval_agent.py --provider anthropic --limit 6       # vrai LLM (clé dans .env), quelques cas d'abord
    python scripts/eval_agent.py --provider ollama --model qwen2.5:3b

Affiche un tableau : exactitude du service, du type, part de « inconnu », taux de preuves inventées. Rien n'est modifié.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from src.agent.agent import DiagnosticAgent
from src.agent.evalset import load_or_build
from src.agent.llm import load_env_file, make_llm
from src.agent.tracing import Tracer
from src.agent.validate import UNKNOWN

DATASET = ROOT / "data" / "processed" / "dataset_v2.parquet"
OUT_DIR = ROOT / "reports" / "agent"


def summarize(rows: list) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    pct = lambda k: round(100 * sum(k(r) for r in rows) / n, 1)
    return {"n": n,
            "service_ok_pct": pct(lambda r: r["service_ok"]),
            "type_ok_pct": pct(lambda r: r["type_ok"]),
            "inconnu_pct": pct(lambda r: r["type_pred"] == UNKNOWN),
            "inventees_pct": pct(lambda r: r["inventees"] > 0),
            "rejetees_pct": pct(lambda r: not r["valide"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=["rules", "anthropic", "gemini", "ollama"], default="rules")
    ap.add_argument("--model", default=None)
    ap.add_argument("--splits", default="val,test", help="val, test ou val,test (la session externe est interdite)")
    ap.add_argument("--limit", type=int, default=0, help="n'évaluer que les N premiers incidents (0 = tous)")
    ap.add_argument("--mlflow", action="store_true", help="envoyer aussi les traces au serveur MLflow (MLFLOW_TRACKING_URI)")
    ap.add_argument("--prompt", default="v1")
    args = ap.parse_args(argv)
    load_env_file()
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())

    cases, missed = load_or_build(DATASET, OUT_DIR / "evalset_cache.json", splits)
    if args.limit:
        cases = cases[:args.limit]
    print(f"Jeu d'évaluation : {len(cases)} incidents ({'+'.join(splits)}) ; {len(missed)} sans alarme (non évalués) : {missed}")

    llm = make_llm(args.provider, args.model)
    tracer = Tracer(trace_file=OUT_DIR / f"traces_eval_{args.provider}.jsonl", mlflow_enabled=args.mlflow)
    agent = DiagnosticAgent(llm, args.prompt, tracer)
    rows = []
    for c in cases:
        d = agent.diagnose(c.event, c.window, tags={"incident": c.incident_id, "split": c.split, "usage": "evaluation"})
        rows.append({"incident": c.incident_id, "split": c.split, "vrai_service": c.truth_service, "vrai_type": c.truth_type,
                     "service_pred": d.diagnostic["service"], "type_pred": d.diagnostic["type"],
                     "service_ok": d.diagnostic["service"] == c.truth_service, "type_ok": d.diagnostic["type"] == c.truth_type,
                     "inventees": len(d.inventees), "valide": d.ok, "confiance": d.diagnostic["confiance"],
                     "tokens": d.trace["attributs"].get("tokens_entree", 0) + d.trace["attributs"].get("tokens_sortie", 0),
                     "cout_usd": d.trace["attributs"].get("cout_estime_usd", 0.0), "erreur_llm": d.llm_error})
        print(f"  {c.incident_id}  vrai={c.truth_type}/{c.truth_service:<11} agent={d.diagnostic['type']}/{d.diagnostic['service']:<11}"
              f" {'OK ' if rows[-1]['type_ok'] and rows[-1]['service_ok'] else '   '}{'[REJETÉE] ' if not d.ok else ''}")
    tracer.flush()

    total = summarize(rows)
    print(f"\nFournisseur : {args.provider} ({getattr(llm, 'model', '?')}), prompt {args.prompt}")
    header = f"{'groupe':<14}{'n':>4}{'service':>10}{'type':>8}{'inconnu':>9}{'inventées':>11}{'rejetées':>10}"
    print(header + "\n" + "-" * len(header))
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["vrai_type"]].append(r)
    for name, grp in [("TOUS", rows)] + sorted(by_type.items()):
        s = summarize(grp)
        print(f"{name:<14}{s['n']:>4}{s['service_ok_pct']:>9}%{s['type_ok_pct']:>7}%{s['inconnu_pct']:>8}%{s['inventees_pct']:>10}%{s['rejetees_pct']:>9}%")
    print(f"\nTokens : {sum(r['tokens'] for r in rows)}   coût estimé : {sum(r['cout_usd'] for r in rows):.4f} $")
    if any(r["erreur_llm"] for r in rows):
        print(f"ATTENTION : {sum(bool(r['erreur_llm']) for r in rows)} appel(s) en erreur (voir la colonne erreur_llm du JSON)")
    for e in tracer.errors:
        print("traçage :", e)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"eval_{args.provider}.json"
    out.write_text(json.dumps({"fournisseur": args.provider, "modele": getattr(llm, "model", "?"), "prompt": args.prompt,
                               "splits": list(splits), "sans_alarme": missed, "resume": total, "cas": rows}, ensure_ascii=False,
                              indent=1, default=str), encoding="utf-8")
    print(f"Détail : {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
