"""Campagne d'incidents : enchaîne des incidents étiquetés avec des périodes normales.

Le plan (types, services, durées, bornes des périodes normales, graine) est défini dans un
fichier YAML de `configs/`. Chaque incident est exécuté par `scripts/inject_incident.py`
(aucun code dupliqué) et écrit sa propre étiquette, reliée à l'identifiant de campagne.

  python scripts/run_campaign.py configs/campaign_pilot.yaml --dry-run   # affiche le plan, ne fait rien
  python scripts/run_campaign.py configs/campaign_pilot.yaml             # lance la campagne
  python scripts/run_campaign.py --resume <campaign_id>                  # reprend après interruption

Prérequis : Docker Desktop, TeaStore, la pile de monitoring et Locust (test en cours,
interface sur le port 8090). Ne pas mettre l'ordinateur en veille pendant la campagne.
Détails : docs/campaigns.md
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inject_incident as ii  # noqa: E402  (réutilisé : Locust, horloge, santé, étiquettes)

INJECT = Path(__file__).resolve().parent / "inject_incident.py"
LOAD_FIELDS = ["campaign_id", "phase", "utc", "epoch", "users_from", "users_to", "spawn_rate", "reason"]


class Abort(Exception):
    """Arrêt de sécurité de la campagne."""


def log(msg):
    print(f"[{ii.utc(time.time())}] {msg}", flush=True)


def fmt_dur(seconds):
    seconds = int(round(seconds))
    h, rest = divmod(seconds, 3600)
    return f"{h} h {rest // 60:02d} min" if h else f"{rest // 60} min {rest % 60:02d} s"


# ------------------------------------------------------------------ configuration
def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    problems = []
    for key in ("campaign", "seed", "warmup_minutes", "normal_minutes", "locust", "incidents"):
        if key not in cfg:
            problems.append(f"clé manquante : {key}")
    if problems:
        sys.exit(f"Configuration invalide ({path}) : " + "; ".join(problems))
    nm, lo = cfg["normal_minutes"], cfg["locust"]
    if not 0 < nm["min"] <= nm["max"]:
        problems.append("normal_minutes : 0 < min <= max")
    if not lo["users_min"] <= lo["start_users"] <= lo["users_max"]:
        problems.append("locust : users_min <= start_users <= users_max")
    if not cfg["incidents"]:
        problems.append("incidents : liste vide")
    for inc in cfg["incidents"]:
        if inc.get("type") not in ii.KINDS:
            problems.append(f"type inconnu : {inc.get('type')} (parmi {', '.join(ii.KINDS)})")
        if inc.get("type") != "spike" and inc.get("service") not in ii.SERVICES:
            problems.append(f"service invalide pour {inc.get('type')} : {inc.get('service')}")
        if not isinstance(inc.get("duration"), int) or inc["duration"] <= 0:
            problems.append(f"duration invalide : {inc}")
    if problems:
        sys.exit(f"Configuration invalide ({path}) :\n  - " + "\n  - ".join(problems))
    risky = sorted({i["service"] for i in cfg["incidents"] if i.get("service") in ("db", "registry")})
    if risky:
        print(f"ATTENTION : {risky} dans le plan. Les séquelles après un arrêt de db/registry "
              "n'ont jamais été vues en conditions réelles.")
    return cfg


def build_plan(cfg):
    """Plan déterministe : même graine + même config = même ordre et mêmes durées normales."""
    rng = random.Random(cfg["seed"])
    items = [dict(inc) for _ in range(cfg.get("repetitions", 1)) for inc in cfg["incidents"]]
    if cfg.get("shuffle", True):
        rng.shuffle(items)
    lo, hi = int(cfg["normal_minutes"]["min"] * 60), int(cfg["normal_minutes"]["max"] * 60)
    plan = []
    for i, it in enumerate(items, 1):
        plan.append({"index": i, "type": it["type"], "service": it.get("service", ""),
                     "value": it.get("value"), "duration": it["duration"],
                     "normal_before_seconds": rng.randint(lo, hi),
                     "state": "pending", "attempts": 0, "incident_id": "", "label_status": ""})
    tail = rng.randint(lo, hi)
    return plan, tail


def estimate(cfg, plan, tail):
    allow = cfg.get("recovery_allowance_seconds", 20)
    warm = cfg["warmup_minutes"] * 60
    inc = sum(p["duration"] + allow for p in plan)
    lo, hi = cfg["normal_minutes"]["min"] * 60, cfg["normal_minutes"]["max"] * 60
    typical = warm + sum(p["normal_before_seconds"] for p in plan) + inc + tail
    return warm + (len(plan) + 1) * lo + inc, typical, warm + (len(plan) + 1) * hi + inc


def print_plan(cfg, plan, tail, campaign_id=None, only_pending=False):
    print(f"Campagne : {cfg['campaign']}   graine : {cfg['seed']}   incidents : {len(plan)}")
    print(f"Chauffe : {cfg['warmup_minutes']} min sans incident (période à exclure)")
    print(f"Périodes normales : {cfg['normal_minutes']['min']} à {cfg['normal_minutes']['max']} min (tirées avec la graine)")
    lc = cfg["locust"]
    print(f"Utilisateurs Locust : {lc['users_min']} à {lc['users_max']}, départ {lc['start_users']}, "
          f"pas max {lc['max_step']} toutes les {lc['change_every_seconds']} s")
    print()
    print(f"{'#':>3}  {'normal avant':>12}  {'incident':<8} {'service':<12} {'durée':>6}  {'valeur':<6}  début estimé")
    t = cfg["warmup_minutes"] * 60
    allow = cfg.get("recovery_allowance_seconds", 20)
    for p in plan:
        t += p["normal_before_seconds"]
        flag = "" if not only_pending else f"  [{p['state']}]"
        print(f"{p['index']:>3}  {fmt_dur(p['normal_before_seconds']):>12}  {p['type']:<8} "
              f"{p['service'] or '-':<12} {p['duration']:>5}s  {str(p['value'] or '-'):<6}  +{fmt_dur(t)}{flag}")
        t += p["duration"] + allow
    print(f"{'fin':>3}  {fmt_dur(tail):>12}  (période normale finale)")
    lo, typ, hi = estimate(cfg, plan, tail)
    print()
    print(f"Durée estimée de ce plan : {fmt_dur(typ)}  (bornes : {fmt_dur(lo)} à {fmt_dur(hi)})")
    print(f"  = chauffe + périodes normales + incidents + {allow}s de rétablissement estimés par incident")
    print("  (le rétablissement réel varie : mesuré environ 10 s sur recommender et db, jamais mesuré sur un plan complet)")


# ------------------------------------------------------------------ journal / charge
def save(path, journal):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


class Load:
    """Pilote le nombre d'utilisateurs Locust pendant les périodes normales."""

    def __init__(self, cfg, campaign_id, path):
        lc = cfg["locust"]
        self.url, self.rate = lc["url"], lc.get("spawn_rate", 2)
        self.lo, self.hi, self.start = lc["users_min"], lc["users_max"], lc["start_users"]
        self.step, self.every = lc["max_step"], lc["change_every_seconds"]
        self.path, self.cid, self.users = path, campaign_id, None

    def _log(self, phase, a, b, reason):
        new = not self.path.exists()
        with self.path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOAD_FIELDS)
            if new:
                w.writeheader()
            now = time.time()
            w.writerow({"campaign_id": self.cid, "phase": phase, "utc": ii.utc(now), "epoch": int(now),
                        "users_from": a, "users_to": b, "spawn_rate": self.rate, "reason": reason})

    def sync(self):
        try:
            _, self.users = ii.locust_current(self.url)
        except RuntimeError as exc:
            raise Abort(str(exc))
        return self.users

    def set(self, users, phase, reason):
        before = self.users
        try:
            ii.locust_swarm(self.url, users, self.rate)
            ok, seen = ii.locust_wait_users(self.url, users)
        except Exception as exc:  # noqa: BLE001
            raise Abort(f"Locust : changement à {users} utilisateurs impossible ({exc})")
        if not ok:
            raise Abort(f"Locust n'a pas atteint {users} utilisateurs (vu : {seen})")
        self.users = users
        self._log(phase, before, users, reason)
        log(f"Locust : {before} -> {users} utilisateurs ({phase}, {reason})")

    def vary(self, rng):
        self.sync()
        new = min(self.hi, max(self.lo, self.users + rng.randint(-self.step, self.step)))
        if new != self.users:
            self.set(new, "normal", "variation")


def normal_period(load, seconds, phase, rng):
    end = time.time() + seconds
    next_change = time.time() + load.every
    while end - time.time() > 0:
        wake = min(end, next_change) if phase == "normal" else end
        time.sleep(min(5, max(0.05, wake - time.time())))
        if phase == "normal" and time.time() >= next_change and end - time.time() > load.every / 2:
            load.vary(rng)
            next_change = time.time() + load.every
        elif phase == "normal" and time.time() >= next_change:
            next_change = end


# ------------------------------------------------------------------ incidents
def last_label(labels, cid, since):
    if not Path(labels).exists():
        return None
    with Path(labels).open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("campaign_id") == cid and int(r["start_epoch"]) >= since - 2]
    return rows[-1] if rows else None


def run_incident(cfg, item, cid, labels, refusal_file=None):
    cmd = [sys.executable, str(INJECT), item["type"], "--duration", str(item["duration"]),
           "--labels", str(labels), "--campaign-id", cid]
    if item["service"]:
        cmd += ["--service", item["service"]]
    if item.get("value") is not None:
        cmd += ["--value", str(item["value"])]
    cmd += [str(x) for x in cfg.get("inject_extra_args", [])]
    if item["type"] == "memory_leak" and refusal_file:
        refusal_file.unlink(missing_ok=True)  # jamais de refus périmé d'un incident précédent
        cmd += ["--refusal-file", str(refusal_file)]
    since = time.time()
    log(f"Incident {item['index']} : {item['type']} {item['service'] or ''} ({item['duration']} s)")
    rc = subprocess.run(cmd).returncode
    return rc, last_label(labels, cid, since)


def memory_refusal(item, rc, row, refusal_file):
    """Détails du refus si, et seulement si, la fuite a été refusée faute de mémoire ; sinon None.

    Les quatre conditions sont exigées ensemble : type memory_leak, code de sortie réservé, aucune
    étiquette écrite (donc rien d'injecté) et fichier de refus présent. Sinon : arrêt de sécurité.
    """
    if item["type"] != "memory_leak" or rc != ii.EXIT_NO_MEMORY or row is not None:
        return None
    try:
        info = json.loads(refusal_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    refusal_file.unlink(missing_ok=True)
    return info if info.get("reason") == "memoire_insuffisante" else None


def reset_all():
    log("Remise à la normale (reset)...")
    subprocess.run([sys.executable, str(INJECT), "reset"])


# ------------------------------------------------------------------ exécution
def preflight(cfg, labels):
    try:
        off = ii.clock_offset(cfg.get("prometheus_url", ii.PROMETHEUS_URL))
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Prometheus injoignable ({exc}) : démarre la pile de monitoring.")
    if abs(off) > ii.MAX_CLOCK_OFFSET_S:
        sys.exit(f"Écart d'horloge {off:+.1f} s (max {ii.MAX_CLOCK_OFFSET_S:.0f} s) : " + ii.CLOCK_FIX)
    try:
        ii.locust_current(cfg["locust"]["url"])
    except RuntimeError as exc:
        sys.exit(str(exc))
    if not ii.app_healthy():
        sys.exit("TeaStore n'est pas sain (page Status ou boutique KO) : corrige avant de lancer la campagne.")
    if Path(labels).exists():
        with Path(labels).open(encoding="utf-8", newline="") as f:
            if next(csv.reader(f), []) != ii.FIELDS:
                sys.exit(f"{labels} a un autre format de colonnes : change labels_file dans la configuration.")
    log(f"Pré-contrôles OK (écart d'horloge {off:+.1f} s, Locust en cours, application saine)")


def execute(journal, jpath, args):
    cfg, plan, cid = journal["config"], journal["plan"], journal["campaign_id"]
    cdir = jpath.parent
    labels = Path(cfg.get("labels_file", str(ii.DEFAULT_LABELS)))
    load = Load(cfg, cid, cdir / "load_changes.csv")
    seed = cfg["seed"]
    load.sync()

    if not journal["warmup_done"]:
        if load.users != load.start:
            load.set(load.start, "warmup", "start")
        else:
            load._log("warmup", load.users, load.users, "start")  # état de départ, aussi enregistré
        t0 = time.time()
        log(f"Chauffe de {cfg['warmup_minutes']} min (période à exclure)")
        normal_period(load, cfg["warmup_minutes"] * 60, "warmup", random.Random(f"{seed}:warmup"))
        journal["excluded_periods"].append({"reason": "warmup", "start_utc": ii.utc(t0), "start_epoch": int(t0),
                                            "end_utc": ii.utc(time.time()), "end_epoch": int(time.time())})
        journal["warmup_done"] = True
        save(jpath, journal)

    for item in plan:
        if item["state"] == "done" or (item["state"] in ("failed", "skipped") and not args.retry_failed):
            continue
        log(f"Période normale de {fmt_dur(item['normal_before_seconds'])} avant l'incident {item['index']}/{len(plan)}")
        normal_period(load, item["normal_before_seconds"], "normal", random.Random(f"{seed}:{item['index']}"))
        item["state"], item["attempts"] = "running", item["attempts"] + 1
        save(jpath, journal)
        refusal_file = cdir / "refusal.json"
        rc, row = run_incident(cfg, item, cid, labels, refusal_file)
        refusal = memory_refusal(item, rc, row, refusal_file)
        if refusal:  # seul cas toléré : on note et on continue, rien n'a été injecté
            item["state"], item["skip"] = "skipped", refusal
            journal.setdefault("skipped", []).append(
                {"index": item["index"], "type": item["type"], "service": item["service"],
                 "value": item.get("value"), **refusal})
            save(jpath, journal)
            log(f"Incident {item['index']} SAUTÉ : mémoire libre {refusal['available_mb']} Mo, "
                f"il en fallait {refusal['required_mb']} Mo. La campagne continue.")
            load.sync()
            continue
        if row is None or rc != 0:
            item["state"] = "failed"
            raise Abort(f"inject_incident.py a échoué (code {rc}) sans produire d'étiquette : "
                        "contrôle d'horloge, application non saine ou autre refus (voir les messages ci-dessus).")
        item.update(incident_id=row["incident_id"], label_status=row["status"])
        journal["executed"].append({k: row[k] for k in ("incident_id", "type", "service", "parameter", "start_epoch",
                                                       "restore_epoch", "recovered_epoch", "recovery_seconds", "status")}
                                   | {"index": item["index"]})
        if row["status"] != "ok":
            item["state"] = "failed"
            raise Abort(f"incident {item['index']} terminé avec le statut '{row['status']}' (attendu : ok).")
        item["state"] = "done"
        save(jpath, journal)
        load.sync()

    log(f"Période normale finale de {fmt_dur(journal['tail_normal_seconds'])}")
    normal_period(load, journal["tail_normal_seconds"], "normal", random.Random(f"{seed}:tail"))


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="fichier YAML de campagne (configs/…)")
    ap.add_argument("--resume", metavar="CAMPAIGN_ID", help="reprendre une campagne interrompue")
    ap.add_argument("--retry-failed", action="store_true", help="à la reprise, refaire aussi les incidents en échec")
    ap.add_argument("--dry-run", action="store_true", help="afficher le plan et la durée estimée, sans rien exécuter")
    ap.add_argument("--campaigns-dir", default="data/raw/campaigns", help="dossier des campagnes (pour --resume)")
    args = ap.parse_args()
    os.chdir(ROOT)  # chemins relatifs identiques à ceux de inject_incident.py

    if args.resume:
        base = Path(args.campaigns_dir) / args.resume
        jpath = base / "journal.json"
        if not jpath.exists():
            sys.exit(f"Journal introuvable : {jpath}")
        journal = json.loads(jpath.read_text(encoding="utf-8"))
        cfg = journal["config"]
        if journal["status"] == "completed":
            sys.exit("Cette campagne est déjà terminée.")
        if args.dry_run:
            print_plan(cfg, journal["plan"], journal["tail_normal_seconds"], args.resume, only_pending=True)
            return
        if any(i["state"] in ("running", "interrupted") for i in journal["plan"]):
            reset_all()
            for i in journal["plan"]:
                if i["state"] in ("running", "interrupted"):
                    i["state"] = "pending"
        journal["status"] = "running"
        journal["resumed"].append(ii.utc(time.time()))
        log(f"Reprise de {args.resume} : {sum(i['state'] == 'done' for i in journal['plan'])} incidents déjà faits")
    else:
        if not args.config:
            ap.error("indique un fichier de configuration, ou --resume <campaign_id>")
        cfg = load_config(args.config)
        plan, tail = build_plan(cfg)
        if args.dry_run:
            print_plan(cfg, plan, tail)
            return
        labels = cfg.get("labels_file", str(ii.DEFAULT_LABELS))
        preflight(cfg, labels)
        now = datetime.now(timezone.utc)
        cid = f"{cfg['campaign']}-{now.strftime('%Y%m%dT%H%M%SZ')}"
        base = Path(cfg.get("output_dir", "data/raw/campaigns")) / cid
        base.mkdir(parents=True, exist_ok=True)
        jpath = base / "journal.json"
        journal = {"campaign_id": cid, "name": cfg["campaign"], "seed": cfg["seed"], "config_file": str(args.config),
                   "config": cfg, "created_utc": ii.utc(now.timestamp()), "started_utc": ii.utc(now.timestamp()),
                   "started_epoch": int(now.timestamp()), "ended_utc": "", "ended_epoch": "", "status": "running",
                   "abort_reason": "", "warmup_done": False, "excluded_periods": [], "labels_file": labels,
                   "load_changes_file": str(base / "load_changes.csv"), "plan": plan, "tail_normal_seconds": tail,
                   "executed": [], "resumed": []}
        save(jpath, journal)
        log(f"Campagne {cid} (graine {cfg['seed']}) — journal : {jpath}")

    code = 0
    try:
        execute(journal, jpath, args)
        journal["status"] = "completed"
    except Abort as exc:
        journal["status"], journal["abort_reason"], code = "aborted", str(exc), 2
        log(f"ARRÊT DE SÉCURITÉ : {exc}")
        reset_all()
    except KeyboardInterrupt:
        journal["status"], code = "interrupted", 130
        for i in journal["plan"]:
            if i["state"] == "running":
                i["state"] = "interrupted"
        log("Interrompu.")
        if any(i["state"] == "interrupted" for i in journal["plan"]):
            reset_all()
    finally:
        now = time.time()
        journal["ended_utc"], journal["ended_epoch"] = ii.utc(now), int(now)
        save(jpath, journal)
    done = sum(i["state"] == "done" for i in journal["plan"])
    log(f"Campagne {journal['status']} : {done}/{len(journal['plan'])} incidents faits. Journal : {jpath}")
    for s in journal.get("skipped", []):
        log(f"  sauté faute de mémoire : #{s['index']} {s['type']} {s['service']} "
            f"({s['available_mb']} Mo libres, {s['required_mb']} Mo requis)")
    if journal["status"] in ("aborted", "interrupted"):
        print(f"Pour reprendre : python scripts/run_campaign.py --resume {journal['campaign_id']}")
    sys.exit(code)


if __name__ == "__main__":
    main()
