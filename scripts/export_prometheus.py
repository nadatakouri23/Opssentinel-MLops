#!/usr/bin/env python3
"""Exporte en Parquet les métriques Prometheus d'une ou plusieurs campagnes d'incidents.

Une ligne toutes les 5 s (comme le scrape de Prometheus), une colonne par série :
`<métrique>__<service ou type de requête>`. Rien n'est inventé : une valeur absente dans
Prometheus reste vide (NaN) dans le fichier. Un fichier de métadonnées (.meta.json) est écrit
à côté (période, métriques, nombre de lignes, valeurs manquantes, trous).

Exemples :
    python scripts/export_prometheus.py --dry-run     # requêtes + période, rien n'est écrit
    python scripts/export_prometheus.py               # export de toutes les campagnes trouvées
    python scripts/export_prometheus.py --campaign main-20261203T020948Z

Le fichier de sortie n'est jamais écrasé : s'il existe déjà, le script s'arrête.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_URL = "http://localhost:9090"
DEFAULT_CAMPAIGNS_DIR = Path("data/raw/campaigns")
STEP = 5  # secondes : pas de l'export = intervalle de scrape de Prometheus
CHUNK_POINTS = 8000  # points par requête (Prometheus refuse au-delà de 11 000 par série)
MIN_GAP_STEPS = 3  # un trou est signalé à partir de 3 pas (15 s)

SVC = "container_label_com_docker_compose_service"
SEL = f'container_label_com_docker_compose_project="teastore",{SVC}!=""'
RATE = "30s"  # fenêtre des rate() : 6 scrapes, comme le tableau de bord Grafana
LAT = "1m"  # fenêtre des latences : comme le tableau de bord Grafana

# nom, requête PromQL, étiquette qui devient le suffixe de colonne, sélecteur brut (pour compter), description
METRICS = [
    ("cpu_cores", f"sum by ({SVC}) (rate(container_cpu_usage_seconds_total{{{SEL}}}[{RATE}]))",
     SVC, f"container_cpu_usage_seconds_total{{{SEL}}}", "CPU utilisé par service (1 = 1 coeur)"),
    # last_over_time(...[10s]) : seulement les vraies mesures des 10 dernières secondes. Sans cela,
    # Prometheus recopie la dernière valeur jusqu'à 5 min quand un conteneur est arrêté (cAdvisor
    # envoie ses propres horodatages, donc pas de marqueur d'obsolescence) : fausse mesure.
    ("memory_working_set_bytes", f"sum by ({SVC}) (last_over_time(container_memory_working_set_bytes{{{SEL}}}[10s]))",
     SVC, f"container_memory_working_set_bytes{{{SEL}}}", "Mémoire (working set) par service, en octets (mesures réelles seulement, pas de recopie)"),
    ("net_rx_bytes_per_s", f"sum by ({SVC}) (rate(container_network_receive_bytes_total{{{SEL}}}[{RATE}]))",
     SVC, f"container_network_receive_bytes_total{{{SEL}}}", "Réseau reçu par service, octets/s"),
    ("net_tx_bytes_per_s", f"sum by ({SVC}) (rate(container_network_transmit_bytes_total{{{SEL}}}[{RATE}]))",
     SVC, f"container_network_transmit_bytes_total{{{SEL}}}", "Réseau émis par service, octets/s"),
    ("locust_rps", f"sum by (name) (rate(locust_requests_total[{RATE}]))",
     "name", "locust_requests_total", "Débit Locust par type de requête, requêtes/s (succès + erreurs)"),
    ("locust_errors_per_s", f'sum by (name) (rate(locust_requests_total{{status="error"}}[{RATE}]))',
     "name", 'locust_requests_total{status="error"}', "Erreurs Locust par type de requête, erreurs/s"),
    ("locust_latency_p50_s", f"histogram_quantile(0.5, sum by (le, name) (rate(locust_request_duration_seconds_bucket[{LAT}])))",
     "name", "locust_request_duration_seconds_bucket", "Latence médiane Locust par type de requête, secondes"),
    ("locust_latency_p95_s", f"histogram_quantile(0.95, sum by (le, name) (rate(locust_request_duration_seconds_bucket[{LAT}])))",
     "name", "locust_request_duration_seconds_bucket", "Latence p95 Locust par type de requête, secondes"),
]
USERS_COLUMN = "locust_users_target"
USERS_NOTE = (
    "Le nombre d'utilisateurs Locust n'existe PAS dans Prometheus (le plugin n'expose que les "
    "requêtes et les durées). La colonne locust_users_target est reconstruite depuis "
    "load_changes.csv de chaque campagne (consigne envoyée à Locust) et, pour les incidents "
    "spike, depuis le paramètre de l'étiquette. C'est une consigne, pas une mesure : elle n'est "
    "pas remplie hors des campagnes, et ne tient pas compte d'un Locust arrêté (voir "
    "no_locust_intervals)."
)


def iso(t) -> str:
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compact(t) -> str:
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y%m%dT%H%M%SZ")


# --------------------------------------------------------------------------- campagnes

def load_campaigns(campaigns_dir: Path, wanted: list[str]) -> list[dict]:
    found = []
    if not campaigns_dir.is_dir():
        raise SystemExit(f"Dossier des campagnes introuvable : {campaigns_dir}")
    for d in sorted(campaigns_dir.iterdir()):
        jf = d / "journal.json"
        if not jf.is_file() or (wanted and d.name not in wanted):
            continue
        j = json.loads(jf.read_text(encoding="utf-8"))
        plan = j.get("plan", [])
        found.append({
            "campaign_id": j.get("campaign_id", d.name),
            "status": j.get("status"),
            "started_epoch": int(j["started_epoch"]),
            "ended_epoch": int(j["ended_epoch"]) if j.get("ended_epoch") else int(time.time()),
            "incidents_planned": len(plan),
            "incidents_done": sum(1 for p in plan if p.get("state") == "done"),
            "excluded_periods": j.get("excluded_periods", []),
            "load_changes_file": str(d / "load_changes.csv"),
            "labels_file": j.get("labels_file"),
        })
    missing = set(wanted) - {c["campaign_id"] for c in found}
    if missing:
        raise SystemExit(f"Campagne(s) introuvable(s) : {sorted(missing)}")
    if not found:
        raise SystemExit(f"Aucune campagne (journal.json) dans {campaigns_dir}")
    return found


# --------------------------------------------------------------------------- Prometheus

def http_json(url: str, params: dict, retries: int = 3) -> dict:
    full = url + "?" + urllib.parse.urlencode(params, doseq=True)
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(full, timeout=120) as r:
                d = json.load(r)
            if d.get("status") != "success":
                raise RuntimeError(f"Prometheus : {d.get('errorType')} {d.get('error')}")
            return d
        except (urllib.error.URLError, TimeoutError, RuntimeError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise SystemExit(f"Prometheus injoignable ou requête refusée ({last}) : {url}")


def query_range(base: str, expr: str, start: int, end: int) -> list[dict]:
    d = http_json(base + "/api/v1/query_range",
                  {"query": expr, "start": start, "end": end, "step": STEP})
    return d["data"]["result"]


def label_values(base: str, selector: str, label: str, start: int, end: int) -> list[str]:
    d = http_json(base + "/api/v1/series", {"match[]": selector, "start": start, "end": end})
    return sorted({s.get(label, "") for s in d["data"]})


def make_chunks(start: int, end: int, points: int) -> list[tuple[int, int]]:
    span = (points - 1) * STEP
    out, t = [], start
    while t <= end:
        e = min(t + span, end)
        out.append((t, e))
        t = e + STEP
    return out


# --------------------------------------------------------------------------- dry-run

def dry_run(args, campaigns, start, end, out_path) -> None:
    rows = (end - start) // STEP + 1
    chunks = make_chunks(start, end, args.chunk_points)
    print("=== DRY-RUN : rien n'est interrogé en masse, rien n'est écrit ===\n")
    print("Campagnes :")
    for c in campaigns:
        print(f"  {c['campaign_id']}  statut={c['status']}  {iso(c['started_epoch'])} -> {iso(c['ended_epoch'])}"
              f"  incidents {c['incidents_done']}/{c['incidents_planned']}")
    print(f"\nPériode exportée : {iso(start)} -> {iso(end)} (UTC)  [epoch {start} -> {end}]")
    print(f"Durée : {(end - start) / 3600:.2f} h ; pas : {STEP} s ; lignes prévues : {rows}")
    print(f"Découpage : {len(chunks)} morceaux de {args.chunk_points} points maximum par requête "
          f"({args.chunk_points * STEP / 3600:.1f} h), soit {len(chunks) * len(METRICS)} requêtes en tout")
    print(f"Prometheus : {args.prometheus_url}")
    age_days = (time.time() - start) / 86400
    flag = "  ATTENTION : au-delà de la rétention (15 j), des données peuvent manquer" if age_days > 15 else ""
    print(f"Début de la période : il y a {age_days:.1f} j (rétention Prometheus : 15 j){flag}\n")
    print("Requêtes (une par métrique, évaluées toutes les 5 s) :")
    total_cols = 0
    for name, expr, label, selector, desc in METRICS:
        try:
            vals = label_values(args.prometheus_url, selector, label, start, end)
        except SystemExit as e:
            print(f"  - {name} : (comptage impossible : {e})")
            vals = []
        total_cols += len(vals)
        print(f"  - {name}  [{desc}]\n      {expr}\n      séries trouvées sur la période : {len(vals)} "
              f"({', '.join(v or '(vide)' for v in vals)})")
    print(f"\nColonne reconstruite : {USERS_COLUMN}\n  {USERS_NOTE}")
    print(f"\nColonnes prévues : {total_cols} colonnes de métriques + {USERS_COLUMN} + timestamp + epoch")
    print(f"Fichier de sortie : {out_path}\nMétadonnées       : {out_path.with_suffix('.meta.json')}")
    print(f"Le fichier {'EXISTE DÉJÀ : le script refusera d' + chr(39) + 'écrire' if out_path.exists() else 'sera créé (il n' + chr(39) + 'existe pas)'}.")
    if any(c["status"] != "completed" for c in campaigns):
        print("\nNote : au moins une campagne n'est pas 'completed' (en cours, arrêtée ou interrompue). "
              "Si elle est reprise, la période de fin changera : refaire un --dry-run avant d'exporter.")


# --------------------------------------------------------------------------- export

def users_target(np, grid, campaigns, labels_files, wanted_ids):
    arr = np.full(len(grid), np.nan)
    for c in campaigns:
        p = Path(c["load_changes_file"])
        if not p.is_file():
            continue
        rows = sorted(csv.DictReader(p.open(encoding="utf-8")), key=lambda r: int(r["epoch"]))
        if not rows:
            continue
        ep = np.array([int(r["epoch"]) for r in rows])
        us = np.array([float(r["users_to"]) for r in rows])
        mask = (grid >= max(c["started_epoch"], ep[0])) & (grid <= c["ended_epoch"])
        idx = np.searchsorted(ep, grid[mask], side="right") - 1
        arr[mask] = us[idx]
    for lf in labels_files:
        p = Path(lf)
        if not p.is_file():
            continue
        for r in csv.DictReader(p.open(encoding="utf-8")):
            if r["type"] == "spike" and r["campaign_id"] in wanted_ids and r.get("parameter"):
                m = (grid >= int(r["start_epoch"])) & (grid < int(r["restore_epoch"]))
                arr[m] = float(r["parameter"])
    return arr


def runs(np, mask, grid, min_steps):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            if j - i + 1 >= min_steps:
                out.append({"start_utc": iso(grid[i]), "end_utc": iso(grid[j]), "seconds": int((j - i + 1) * STEP)})
            i = j + 1
        else:
            i += 1
    return out


def export(args, campaigns, start, end, out_path) -> None:
    import numpy as np
    import pandas as pd

    grid = np.arange(start, end + 1, STEP, dtype="int64")
    chunks = make_chunks(start, end, args.chunk_points)
    columns: dict[str, "np.ndarray"] = {}
    metric_info = []
    for name, expr, label, _selector, desc in METRICS:
        data: dict[str, "np.ndarray"] = {}
        for k, (a, b) in enumerate(chunks, 1):
            print(f"  {name}: morceau {k}/{len(chunks)} ({iso(a)} -> {iso(b)})", flush=True)
            for r in query_range(args.prometheus_url, expr, a, b):
                lab = r["metric"].get(label, "")
                arr = data.setdefault(lab, np.full(len(grid), np.nan))
                for ts, v in r["values"]:
                    i = int(round((float(ts) - start) / STEP))
                    if 0 <= i < len(grid):
                        arr[i] = float(v)
        cols = []
        for lab in sorted(data):
            col = f"{name}__{lab}"
            columns[col] = data[lab]
            cols.append(col)
        metric_info.append({"name": name, "promql": expr, "description": desc, "columns": cols})

    ids = {c["campaign_id"] for c in campaigns}
    labels_files = sorted({c["labels_file"] for c in campaigns if c.get("labels_file")})
    columns[USERS_COLUMN] = users_target(np, grid, campaigns, labels_files, ids)

    df = pd.DataFrame({"epoch": grid})
    df.insert(0, "timestamp", pd.to_datetime(grid, unit="s", utc=True))
    df = pd.concat([df, pd.DataFrame(columns)], axis=1)

    value_cols = [c for c in df.columns if c not in ("timestamp", "epoch")]
    infra = [c for c in value_cols if c.split("__")[0] in {m[0] for m in METRICS[:4]}]
    locust = [c for c in value_cols if c.split("__")[0] in {m[0] for m in METRICS[4:]}]
    meta = {
        "exported_utc": iso(time.time()),
        "prometheus_url": args.prometheus_url,
        "step_seconds": STEP,
        "rate_window": RATE,
        "latency_window": LAT,
        "period": {"start_utc": iso(start), "end_utc": iso(end), "start_epoch": start, "end_epoch": end},
        "campaigns": campaigns,
        "rows": int(len(df)),
        "columns_total": len(value_cols),
        "metrics": metric_info,
        "users_column": {"name": USERS_COLUMN, "note": USERS_NOTE},
        "missing_values": {
            c: {"missing": int(df[c].isna().sum()), "fraction": round(float(df[c].isna().mean()), 4)}
            for c in value_cols
        },
        "no_infra_intervals": runs(np, df[infra].isna().all(axis=1).to_numpy(), grid, MIN_GAP_STEPS),
        "no_locust_intervals": runs(np, df[locust].isna().all(axis=1).to_numpy(), grid, MIN_GAP_STEPS),
        "notes": [
            "Valeurs absentes laissées vides (NaN) : aucune valeur n'est inventée ni interpolée.",
            "no_infra_intervals : aucune mesure de conteneur (Prometheus ou cAdvisor arrêtés). "
            "no_locust_intervals : aucune mesure Locust (Locust arrêté ou non scrapé).",
            "Un service arrêté par un incident stop laisse des NaN sur ses colonnes : c'est un signal, pas un trou de collecte.",
            "locust_errors_per_s est vide tant qu'aucune erreur de ce type n'a été vue depuis le démarrage de Locust "
            "(la série n'existe pas encore) : vide ne veut pas dire 0.",
            "Les périodes excluded_periods des campagnes (chauffe) sont à exclure de l'entraînement.",
        ],
    }
    if out_path.exists():
        raise SystemExit(f"Refus d'écraser {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, engine="pyarrow", index=False)
    out_path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nExport terminé : {len(df)} lignes, {len(value_cols)} colonnes de valeurs")
    print(f"  {out_path}\n  {out_path.with_suffix('.meta.json')}")
    print(f"  trous sans mesure de conteneur : {len(meta['no_infra_intervals'])} ; sans mesure Locust : {len(meta['no_locust_intervals'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaigns-dir", type=Path, default=DEFAULT_CAMPAIGNS_DIR)
    ap.add_argument("--campaign", action="append", default=[], help="identifiant de campagne (répétable) ; défaut : toutes")
    ap.add_argument("--start", help="début UTC ISO (ex. 2026-12-03T00:32:06Z), remplace celui des campagnes")
    ap.add_argument("--end", help="fin UTC ISO, remplace celle des campagnes")
    ap.add_argument("--prometheus-url", default=DEFAULT_URL)
    ap.add_argument("--chunk-points", type=int, default=CHUNK_POINTS)
    ap.add_argument("--output", type=Path, help="fichier .parquet (défaut : data/raw/prometheus_export_<début>_<fin>.parquet)")
    ap.add_argument("--dry-run", action="store_true", help="affiche la période et les requêtes, n'exporte rien")
    args = ap.parse_args()
    if not 100 <= args.chunk_points <= 10000:
        raise SystemExit("--chunk-points doit être entre 100 et 10000 (limite Prometheus : 11 000)")

    def parse(s: str) -> int:
        return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())

    campaigns = load_campaigns(args.campaigns_dir, args.campaign)
    start = parse(args.start) if args.start else min(c["started_epoch"] for c in campaigns)
    end = parse(args.end) if args.end else max(c["ended_epoch"] for c in campaigns)
    start -= start % STEP
    end -= end % STEP
    if end <= start:
        raise SystemExit("Période vide : la fin doit être après le début")
    out_path = args.output or Path("data/raw") / f"prometheus_export_{compact(start)}_{compact(end)}.parquet"
    if args.dry_run:
        dry_run(args, campaigns, start, end, out_path)
    else:
        if out_path.exists():
            raise SystemExit(f"Refus d'écraser {out_path}")
        export(args, campaigns, start, end, out_path)


if __name__ == "__main__":
    main()
