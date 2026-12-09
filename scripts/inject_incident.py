"""Injecte un incident sur un service TeaStore, remet tout à la normale, mesure le
rétablissement et écrit une étiquette (heures UTC + epoch) pour l'entraînement futur.

Exemples (depuis la racine du projet, Docker Desktop démarré, TeaStore et Locust lancés) :
  python scripts/inject_incident.py stop   --service recommender --duration 60
  python scripts/inject_incident.py pause  --service recommender --duration 60
  python scripts/inject_incident.py cpu    --service webui --value 0.25 --duration 120
  python scripts/inject_incident.py memory --service auth --duration 120          # limite = ~120 % de l'usage
  python scripts/inject_incident.py memory_leak --service recommender --duration 180   # fuite simulée : +50 Mo / 15 s, plafond 600 Mo
  python scripts/inject_incident.py spike  --value 100 --duration 180             # pilote Locust (port 8090)
  python scripts/inject_incident.py check-clock                                   # écart horloge Windows / Prometheus
  python scripts/inject_incident.py reset                                         # remet TOUT à la normale
Ajouter --dry-run pour voir les commandes sans rien exécuter. Détails : docs/incidents.md

Le script n'utilise que le CLI `docker` et l'interface web de Locust ; il ne modifie ni le
Compose de TeaStore, ni le monitoring, ni les données.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT = "teastore"
SERVICES = ["registry", "db", "persistence", "auth", "image", "recommender", "webui"]
KINDS = ["stop", "pause", "cpu", "memory", "memory_leak", "spike"]
# memory_leak : un processus Perl lancé DANS le conteneur (docker exec) réserve de la mémoire par
# paliers. Aucune limite Docker n'est modifiée et rien n'est tué. Le conteneur compte cette
# mémoire (cgroup), donc cAdvisor la voit monter. Le script s'arrête seul après sa durée de vie
# (alarm), même si le script d'injection plante.
LEAK_PID = "/tmp/ops_leak.pid"   # volontairement SANS le mot-clé du processus (voir leak_kill)
LEAK_TAG = "opssentinel_leak"    # premier argument du processus Perl (sert à le retrouver)
LEAK_PERL = (r"my($t,$r,$i,$c,$l)=@ARGV;open(F,'>','/tmp/ops_leak.pid')||die;print F $$;close F;alarm($l);"
             r"my $s=int($r*1048576);my $m=int($c*1048576);my $n=0;my @k;"
             r"while(1){if($n+$s<=$m){my $b='';vec($b,$s-1,8)=1;push @k,\$b;$n+=$s}sleep($i)}")
LEAK_MAX_CAP_MB = 1024   # plafond maximal accepté
LEAK_MIN_FREE_MB = 1500  # mémoire libre à garder dans la VM en plus du plafond
# Code de sortie réservé à UN SEUL cas : fuite refusée faute de mémoire libre (rien n'a été touché).
# run_campaign.py saute alors l'incident ; tout autre code non nul arrête la campagne.
EXIT_NO_MEMORY = 3
BASE_URL = "http://localhost:8080/tools.descartes.teastore.webui"
STATUS_URL = BASE_URL + "/status"
SHOP_URLS = [BASE_URL + "/", BASE_URL + "/category?page=1&category=2",
             BASE_URL + "/product?id=7", BASE_URL + "/login"]
# Texte attendu dans la page Status (colonne "Status") quand un service est réellement prêt.
READY = {"webui": "OK", "auth": "OK", "persistence": "populated",
         "recommender": "trained", "image": "populated"}
PROMETHEUS_URL = "http://localhost:9090"
MAX_CLOCK_OFFSET_S = 2.0
DEFAULT_LABELS = Path("data/raw/incident_labels_v4.csv")
STATE_FILE = Path("data/raw/.incident_state.json")
FIELDS = ["incident_id", "campaign_id", "type", "service", "parameter",
          "start_utc", "start_epoch", "restore_utc", "restore_epoch",
          "recovered_utc", "recovered_epoch", "recovery_seconds", "status",
          "oom_killed", "restarted", "side_effects", "clock_offset_s"]
CPU_PERIOD = 100000  # microsecondes, valeur standard de Docker
CONSECUTIVE_OK = 5   # requêtes boutique réussies d'affilée pour déclarer "rétabli"


# ----------------------------------------------------------------- utilitaires
def utc(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds")


def run(cmd, dry, check=True):
    print("  $ " + " ".join(cmd))
    if dry:
        return ""
    res = subprocess.run(cmd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Échec : {' '.join(cmd)}\n{res.stderr.strip()}")
    return res.stdout.strip()


def container_id(service, dry, include_stopped=False):
    cmd = ["docker", "ps", "-q",
           "--filter", f"label=com.docker.compose.project={PROJECT}",
           "--filter", f"label=com.docker.compose.service={service}"]
    if include_stopped:
        cmd.insert(2, "-a")
    ids = subprocess.run(cmd, capture_output=True, text=True).stdout.split()
    if not ids:
        if dry:
            return "<id-du-conteneur>"
        raise RuntimeError(f"Conteneur introuvable pour le service '{service}' "
                           f"(TeaStore est-il démarré ?)")
    return ids[0]


def inspect_state(cid):
    out = subprocess.run(
        ["docker", "inspect", "--format",
         "{{.State.Running}}|{{.State.Paused}}|{{.State.OOMKilled}}|{{.State.StartedAt}}|{{.RestartCount}}", cid],
        capture_output=True, text=True).stdout.strip().split("|")
    return {"running": out[0] == "true", "paused": out[1] == "true",
            "oom": out[2] == "true", "started_at": out[3], "restarts": int(out[4])}


def vm_memory_bytes():
    return run(["docker", "info", "--format", "{{.MemTotal}}"], False)


UNITS = {"": 1, "b": 1, "k": 1024, "kib": 1024, "kb": 1000, "m": 1024 ** 2, "mib": 1024 ** 2,
         "mb": 1000 ** 2, "g": 1024 ** 3, "gib": 1024 ** 3, "gb": 1000 ** 3}


def parse_size(text):
    m = re.fullmatch(r"\s*([\d.]+)\s*([a-zA-Z]*)\s*", text)
    if not m or m.group(2).lower() not in UNITS:
        raise ValueError(f"Taille illisible : {text!r} (exemples : 300m, 1g)")
    return int(float(m.group(1)) * UNITS[m.group(2).lower()])


def used_memory_bytes(cid):
    out = run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", cid], False)
    return parse_size(out.split("/")[0])


def vm_available_mb(cid):
    """Mémoire disponible (Mo) dans la VM Docker, lue depuis /proc/meminfo d'un conteneur."""
    out = run(["docker", "exec", cid, "sh", "-c", "grep MemAvailable /proc/meminfo"], False)
    return int(out.split()[1]) // 1024


def refuse_no_memory(refusal_file, service, available_mb, required_mb):
    """Refuse la fuite faute de mémoire libre : aucune étiquette, code de sortie EXIT_NO_MEMORY."""
    print(f"Pas assez de mémoire libre dans la VM Docker ({available_mb} Mo disponibles, il en faut "
          f"{required_mb} Mo = plafond + {LEAK_MIN_FREE_MB} Mo de marge). Refusé, aucune étiquette écrite.",
          file=sys.stderr)
    if refusal_file:
        refusal_file.write_text(json.dumps({
            "reason": "memoire_insuffisante", "service": service, "available_mb": available_mb,
            "required_mb": required_mb, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }), encoding="utf-8")
    sys.exit(EXIT_NO_MEMORY)


def leak_kill(cid, dry):
    """Arrête le processus de fuite d'un conteneur (par son PID, puis par son marqueur).

    Le motif `[o]pssentinel_leak` ne se reconnaît pas lui-même : sans cette astuce, pkill
    tuerait aussi le shell qui l'exécute. Ne fait rien si aucun processus n'existe.
    """
    sh = (f"if [ -f {LEAK_PID} ]; then kill $(cat {LEAK_PID}) 2>/dev/null; rm -f {LEAK_PID}; fi; "
          f"pkill -f '[{LEAK_TAG[0]}]{LEAK_TAG[1:]}' 2>/dev/null; true")
    run(["docker", "exec", cid, "sh", "-c", sh], dry, check=False)


def http_get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


# ------------------------------------------------- santé de l'application TeaStore
def read_status():
    """Lit la page Status de TeaStore : {service: (classe_css, texte)} ou None si injoignable."""
    try:
        code, html = http_get(STATUS_URL)
    except Exception:  # noqa: BLE001
        return None
    if code != 200:
        return None
    res = {}
    for row in re.findall(r"<tr>(.*?)</tr>", html, re.S):
        tds = re.findall(r"<td([^>]*)>(.*?)</td>", row, re.S)
        if len(tds) >= 4:
            name = re.sub(r"<[^>]+>|\s+", " ", tds[0][1]).strip().lower()
            text = re.sub(r"<[^>]+>|\s+", " ", tds[-1][1]).strip()
            res[name] = (tds[-1][0], text)
    return res


def not_ready(status):
    """Services pas prêts d'après la page Status (liste vide = les 5 services sont OK)."""
    bad = []
    for name, token in READY.items():
        cls_text = (status or {}).get(name)
        if not cls_text or "success" not in cls_text[0] or token not in cls_text[1]:
            bad.append(name)
    return bad


def shop_ok(n=CONSECUTIVE_OK):
    """n requêtes consécutives à la boutique, toutes en HTTP 200."""
    for i in range(n):
        try:
            code, _ = http_get(SHOP_URLS[i % len(SHOP_URLS)])
        except Exception:  # noqa: BLE001
            return False
        if code != 200:
            return False
    return True


def app_healthy():
    return read_status() is not None and not not_ready(read_status()) and shop_ok()


def is_down(status, name):
    """Service hors ligne ou en erreur d'après la page Status.

    Ni « OK » (class success), ni « en préparation » (class warning, ex. « Training »,
    observé sur recommender) : ceux-là ne sont JAMAIS redémarrés. Une ligne absente compte
    comme hors ligne.
    """
    row = (status or {}).get(name)
    if row is None:
        return True
    return "success" not in row[0] and "warning" not in row[0]


def wait_recovery(timeout, grace, injected_service, side_effects):
    """Retourne l'epoch du rétablissement, ou None si délai dépassé.

    Rétabli = les 5 services « OK » (page Status) ET 5 requêtes boutique consécutives en 200.
    Si, après `grace` s, un service DÉPENDANT (≠ service injecté) est toujours hors ligne ou
    en erreur (pas « en préparation »), il est redémarré une seule fois et noté dans
    side_effects.
    """
    t0 = time.time()
    restarted = set()
    while time.time() - t0 < timeout:
        status = read_status()
        bad = not_ready(status) if status is not None else list(READY)
        if status is not None and not bad:
            if shop_ok():
                return time.time()
        elif status is not None and time.time() - t0 > grace:
            for name in bad:
                if name == injected_service or name in restarted or not is_down(status, name):
                    continue
                restarted.add(name)
                try:
                    cid = container_id(name, False)
                    print(f"  séquelle : '{name}' toujours hors ligne après {grace} s -> redémarrage")
                    run(["docker", "restart", cid], False)
                    side_effects.append(f"restart:{name}")
                except Exception as exc:  # noqa: BLE001
                    side_effects.append(f"restart_failed:{name}")
                    print(f"  redémarrage de {name} impossible : {exc}")
        time.sleep(2)
    return None


# ------------------------------------------------------- horloge Windows / Prometheus
def clock_offset(prom_url):
    """Écart (s) = heure locale UTC - heure de Prometheus (donc de la VM Docker).

    Positif : Windows est en avance sur Prometheus. L'heure locale est prise au milieu de
    l'aller-retour HTTP pour neutraliser la latence de la requête.
    """
    t0 = time.time()
    with urllib.request.urlopen(prom_url.rstrip("/") + "/api/v1/query?query=time()", timeout=5) as r:
        data = json.load(r)
    t1 = time.time()
    return (t0 + t1) / 2 - float(data["data"]["result"][1])


def cmd_check_clock(args):
    try:
        off = clock_offset(args.prometheus_url)
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Prometheus injoignable sur {args.prometheus_url} ({exc}). Démarre la pile de monitoring.")
    now = time.time()
    print(f"Heure locale UTC : {utc(now)}")
    print(f"Heure Prometheus : {utc(now - off)}")
    print(f"Écart (local - Prometheus) : {off:+.1f} s (seuil : {MAX_CLOCK_OFFSET_S:.0f} s)")
    if abs(off) > MAX_CLOCK_OFFSET_S:
        print("ÉCART TROP GRAND : " + CLOCK_FIX)
        sys.exit(1)
    print("Horloges alignées.")


CLOCK_FIX = ("les étiquettes seraient décalées par rapport aux données de Prometheus. "
             "Corrige : redémarre Docker Desktop (menu de l'icône > Restart), ou exécute "
             "`wsl --shutdown` dans PowerShell puis relance Docker Desktop et la pile de "
             "monitoring. Vérifie ensuite avec : python scripts/inject_incident.py check-clock")


# ---------------------------------------------------------------- Locust (pic)
def locust_get(url):
    with urllib.request.urlopen(url.rstrip("/") + "/stats/requests", timeout=5) as r:
        return json.load(r)


def locust_swarm(url, users, rate):
    data = urllib.parse.urlencode({"user_count": users, "spawn_rate": rate}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/swarm", data=data, method="POST")
    with urllib.request.urlopen(req, timeout=10) as r:
        body = json.load(r)
    if not body.get("success"):
        raise RuntimeError(f"Locust a refusé /swarm : {body}")


def locust_wait_users(url, target, timeout=30):
    """Attend que Locust affiche `target` utilisateurs ; retourne (atteint, nombre_vu)."""
    seen = None
    end = time.time() + timeout
    while time.time() < end:
        try:
            seen = int(locust_get(url)["user_count"])
        except Exception:  # noqa: BLE001
            seen = None
        if seen == target:
            return True, seen
        time.sleep(1)
    return False, seen


def locust_current(url):
    """(état, nombre d'utilisateurs) ou lève une erreur claire si Locust ne répond pas."""
    try:
        d = locust_get(url)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Locust ne répond pas sur {url} ({exc}). Lance Locust d'abord.")
    if d.get("state") not in ("running", "spawning"):
        raise RuntimeError(f"Locust répond mais aucun test n'est en cours (état : {d.get('state')}). "
                           "Démarre un test dans l'interface Locust d'abord.")
    return d["state"], int(d["user_count"])


# ------------------------------------------------------------ étiquettes (CSV)
def append_label(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), [])
        if header != FIELDS:
            sys.exit(f"{path} existe avec un autre format de colonnes : je n'y écris pas. "
                     f"Utilise --labels avec un autre nom de fichier.")
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


# ------------------------------------------------------------------- incidents
def inject(kind, cid, value, dry, leak=None):
    """Applique l'incident Docker ; retourne la fonction qui le défait."""
    if kind == "memory_leak":
        rate, interval, cap, lifetime = leak
        leak_kill(cid, dry)  # nettoie un éventuel processus oublié avant de commencer
        run(["docker", "exec", "-d", cid, "perl", "-e", LEAK_PERL, LEAK_TAG,
             f"{rate:g}", str(interval), str(cap), str(lifetime)], dry)
        if not dry:
            time.sleep(2)
            alive = run(["docker", "exec", cid, "sh", "-c",
                         f"kill -0 $(cat {LEAK_PID} 2>/dev/null) 2>/dev/null && echo oui || echo non"],
                        False, check=False)
            if alive != "oui":
                leak_kill(cid, False)
                raise RuntimeError("le processus de fuite de mémoire n'a pas démarré dans le conteneur")
        return lambda: leak_kill(cid, dry)
    if kind == "stop":
        run(["docker", "stop", cid], dry)
        return lambda: run(["docker", "start", cid], dry)
    if kind == "pause":
        run(["docker", "pause", cid], dry)
        return lambda: run(["docker", "unpause", cid], dry)
    if kind == "cpu":
        quota = str(int(float(value) * CPU_PERIOD))
        run(["docker", "update", "--cpu-period", str(CPU_PERIOD), "--cpu-quota", quota, cid], dry)
        return lambda: run(["docker", "update", "--cpu-quota", "-1", cid], dry)
    if kind == "memory":
        run(["docker", "update", "--memory", str(value), "--memory-swap", str(value), cid], dry)
        # `--memory 0` ne retire PAS la limite (testé) : on remonte la limite à la mémoire
        # totale de la VM Docker, ce qui équivaut à aucune limite.
        total = "<mémoire-totale-VM>" if dry else vm_memory_bytes()
        return lambda: run(["docker", "update", "--memory", total, "--memory-swap", total, cid], dry)
    raise ValueError(kind)


def cmd_incident(args):
    kind, dry = args.kind, args.dry_run
    service = args.service or ""
    if kind != "spike" and service not in SERVICES:
        sys.exit(f"--service obligatoire parmi : {', '.join(SERVICES)}")
    side_effects = []
    cid = None
    value = args.value or ""
    leak = used_before = None

    # ---- vérifications AVANT de toucher à quoi que ce soit (aucune étiquette si échec)
    clock_off = ""
    try:
        off = clock_offset(args.prometheus_url)
        clock_off = round(off, 1)
        print(f"  écart d'horloge local - Prometheus : {off:+.1f} s")
        if abs(off) > MAX_CLOCK_OFFSET_S and not dry:
            sys.exit(f"Écart d'horloge de {off:+.1f} s (max {MAX_CLOCK_OFFSET_S:.0f} s) : " + CLOCK_FIX)
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        if not dry:
            sys.exit(f"Prometheus injoignable ({exc}) : impossible de vérifier l'horloge. "
                     "Démarre la pile de monitoring.")
        print(f"  (dry-run) horloge non vérifiée, Prometheus injoignable : {exc}")
    if not dry and not args.force and not app_healthy():
        sys.exit("TeaStore n'est pas sain avant l'incident (page Status ou boutique KO) : "
                 "mesure de rétablissement impossible. Corrige d'abord, ou ajoute --force.")
    orig_users = None
    if kind == "spike":
        value = value or "100"
        if not dry:
            try:
                _, orig_users = locust_current(args.locust_url)
            except RuntimeError as exc:
                sys.exit(str(exc))
        else:
            orig_users = "<utilisateurs d'origine>"
    else:
        cid = container_id(service, dry)
        if kind == "cpu":
            value = value or "0.25"
        if kind == "memory":
            if dry:
                used, limit = 0, parse_size(value) if value else 0
                print("  (dry-run) mémoire utilisée mesurée via : docker stats --no-stream <id>")
                value = str(limit) if value else "<120 % de la mémoire utilisée>"
            else:
                used = used_memory_bytes(cid)
                limit = parse_size(value) if value else int(used * 1.2)
                print(f"  mémoire utilisée : {used / 1024**2:.0f} MiB ; limite choisie : {limit / 1024**2:.0f} MiB")
                if limit < used and not args.allow_kill:
                    sys.exit(f"Limite ({limit / 1024**2:.0f} MiB) inférieure à la mémoire utilisée "
                             f"({used / 1024**2:.0f} MiB) : le service serait tué. Refusé. "
                             "Ajoute --allow-kill si c'est voulu.")
                value = str(limit)
        if kind == "memory_leak":
            rate = float(value) if value else 50.0
            interval, cap = args.leak_interval, args.leak_cap
            if rate <= 0 or interval <= 0 or cap < rate or cap > LEAK_MAX_CAP_MB:
                sys.exit(f"Paramètres de fuite invalides : {rate:g} Mo toutes les {interval} s, plafond {cap} Mo "
                         f"(le plafond doit être entre le pas et {LEAK_MAX_CAP_MB} Mo).")
            leak = (rate, interval, cap, args.duration + 60)
            value = f"{rate:g}MB/{interval}s,cap{cap}MB"
            if dry:
                print("  (dry-run) mémoire disponible de la VM lue via : docker exec <id> grep MemAvailable /proc/meminfo")
            else:
                avail = vm_available_mb(cid)
                used_before = used_memory_bytes(cid)
                print(f"  mémoire du conteneur : {used_before / 1024**2:.0f} MiB ; disponible dans la VM : {avail} Mo ; "
                      f"fuite : +{rate:g} Mo toutes les {interval} s, plafond {cap} Mo")
                if avail < cap + LEAK_MIN_FREE_MB:
                    refuse_no_memory(args.refusal_file, service, avail, cap + LEAK_MIN_FREE_MB)
    iid = uuid.uuid4().hex[:8]
    print(f"Incident {iid} : {kind} {service} {value} pendant {args.duration} s")

    before = inspect_state(cid) if (cid and not dry) else None
    restore = None
    start = time.time()
    status = "ok"
    snapshot = None
    restore_epoch = None
    try:
        if kind == "spike":
            if not dry:
                STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
                STATE_FILE.write_text(json.dumps({"locust_url": args.locust_url, "users": orig_users,
                                                  "spawn_rate": args.spawn_rate}), encoding="utf-8")
            print(f"  $ POST {args.locust_url}/swarm user_count={value} spawn_rate={args.spawn_rate} "
                  f"(utilisateurs d'origine : {orig_users})")
            if not dry:
                locust_swarm(args.locust_url, int(value), args.spawn_rate)
                reached, seen = locust_wait_users(args.locust_url, int(value))
                print(f"  Locust affiche {seen} utilisateurs (cible {value}) : "
                      f"{'atteint' if reached else 'NON atteint'}")
                if not reached:
                    side_effects.append(f"locust_peak_not_reached:{seen}")
            def restore():
                print(f"  $ POST {args.locust_url}/swarm user_count={orig_users}")
                if not dry:
                    locust_swarm(args.locust_url, orig_users, args.spawn_rate)
                    reached, seen = locust_wait_users(args.locust_url, orig_users)
                    print(f"  Locust affiche {seen} utilisateurs (valeur d'origine {orig_users}) : "
                          f"{'rétabli' if reached else 'NON rétabli'}")
                    if not reached:
                        raise RuntimeError(f"Locust n'est pas revenu à {orig_users} utilisateurs (vu : {seen})")
        else:
            restore = inject(kind, cid, value, dry, leak)
        if dry:
            print(f"  (dry-run) attente de {args.duration} s ignorée")
        else:
            end = time.time() + args.duration
            while time.time() < end:
                left = int(end - time.time())
                print(f"  incident en cours... encore {left} s (Ctrl+C = arrêt et remise à la normale)")
                time.sleep(min(30, max(1, left)))
    except KeyboardInterrupt:
        status = "interrupted"
        print("\nInterrompu : remise à la normale.")
    except Exception as exc:  # noqa: BLE001
        status = "INJECT_FAILED"
        print(f"ERREUR pendant l'incident : {exc}", file=sys.stderr)
    finally:
        if cid and not dry:
            snapshot = inspect_state(cid)  # AVANT la remise en marche (OOMKilled y est encore visible)
        if kind == "memory_leak" and cid and not dry and restore:
            try:  # pour contrôle : mémoire en fin d'incident, juste avant d'arrêter la fuite
                print(f"  mémoire du conteneur en fin d'incident : {used_memory_bytes(cid) / 1024**2:.0f} MiB "
                      f"(avant : {used_before / 1024**2:.0f} MiB)")
            except Exception:  # noqa: BLE001
                pass
        if restore:
            try:
                restore()
                if cid and not dry:
                    now = inspect_state(cid)
                    if now["paused"]:
                        run(["docker", "unpause", cid], False)
                        side_effects.append("unpause_needed")
                    elif not now["running"]:
                        run(["docker", "start", cid], False)
                        if kind != "stop":
                            side_effects.append("start_needed_after_kill")
                restore_epoch = time.time()
                if kind == "spike" and not dry:
                    STATE_FILE.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                status = "RESTORE_FAILED"
                restore_epoch = time.time()
                print(f"ERREUR à la remise à la normale : {exc}\n"
                      "Lance : python scripts/inject_incident.py reset", file=sys.stderr)
        elif restore_epoch is None:
            restore_epoch = time.time()

    oom = restarted = ""
    if snapshot and before:
        oom = snapshot["oom"]
        restarted = (snapshot["started_at"] != before["started_at"]
                     or snapshot["restarts"] > before["restarts"])

    recovered_epoch = None
    recovery_seconds = ""
    if dry:
        print("  (dry-run) mesure du rétablissement ignorée (page Status + 5 requêtes boutique)")
    elif status != "RESTORE_FAILED":
        print(f"Mesure du rétablissement (délai max {args.recovery_timeout} s)...")
        recovered_epoch = wait_recovery(args.recovery_timeout, args.grace, service, side_effects)
        if recovered_epoch:
            recovery_seconds = round(recovered_epoch - restore_epoch, 1)
        elif status == "ok":
            status = "NOT_RECOVERED"

    row = {"incident_id": iid, "campaign_id": args.campaign_id, "type": kind, "service": service, "parameter": value,
           "start_utc": utc(start), "start_epoch": int(start),
           "restore_utc": utc(restore_epoch), "restore_epoch": int(restore_epoch),
           "recovered_utc": utc(recovered_epoch) if recovered_epoch else "",
           "recovered_epoch": int(recovered_epoch) if recovered_epoch else "",
           "recovery_seconds": recovery_seconds, "status": status,
           "oom_killed": oom, "restarted": restarted, "side_effects": ";".join(side_effects),
           "clock_offset_s": clock_off}
    if dry:
        print("(dry-run) étiquette non écrite :", row)
    else:
        append_label(args.labels, row)
        print(f"Étiquette ajoutée dans {args.labels} :")
        for k, v in row.items():
            print(f"  {k} = {v}")
    print("Laisse ~5 minutes de fonctionnement normal avant l'incident suivant.")


def cmd_reset(args):
    dry = args.dry_run
    total = None
    for service in SERVICES:
        try:
            cid = container_id(service, dry, include_stopped=True)
        except RuntimeError as exc:
            print(f"  ignoré : {exc}")
            continue
        if dry:
            run(["docker", "unpause", cid], True)
            run(["docker", "start", cid], True)
        else:
            st = inspect_state(cid)
            if st["paused"]:
                run(["docker", "unpause", cid], False, check=False)
            if not st["running"]:
                run(["docker", "start", cid], False, check=False)
        if dry or inspect_state(cid)["running"]:
            leak_kill(cid, dry)  # arrête une éventuelle fuite de mémoire simulée
        run(["docker", "update", "--cpu-quota", "-1", cid], dry, check=False)
        total = total or ("<mémoire-totale-VM>" if dry else vm_memory_bytes())
        run(["docker", "update", "--memory", total, "--memory-swap", total, cid], dry, check=False)
    if STATE_FILE.exists() or dry:
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}
            users = state.get("users", "<utilisateurs d'origine>")
            url = state.get("locust_url", "http://localhost:8090")
            print(f"  $ POST {url}/swarm user_count={users} (retour au nombre d'utilisateurs d'origine)")
            if not dry and state:
                locust_swarm(url, int(users), state.get("spawn_rate", 10))
                STATE_FILE.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  Locust non remis à sa valeur (fais-le à la main dans l'interface) : {exc}")
    print("Reset terminé : services démarrés/réactivés, limites CPU/mémoire retirées.")


def main():
    for stream in (sys.stdout, sys.stderr):  # accents corrects dans la console Windows
        stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="kind", required=True)
    for kind in KINDS:
        s = sub.add_parser(kind)
        s.add_argument("--service", choices=SERVICES)
        s.add_argument("--value", help="cpu : coeurs (0.25) ; memory : limite (300m) ; memory_leak : Mo ajoutés "
                                       "à chaque palier (défaut 50) ; spike : utilisateurs (défaut 100)")
        if kind == "memory_leak":
            s.add_argument("--leak-interval", type=int, default=15, help="memory_leak : secondes entre deux paliers (défaut 15)")
            s.add_argument("--refusal-file", type=Path,
                           help="memory_leak : fichier JSON écrit si la fuite est refusée faute de mémoire")
            s.add_argument("--leak-cap", type=int, default=600,
                           help=f"memory_leak : plafond total en Mo (défaut 600, max {LEAK_MAX_CAP_MB})")
        s.add_argument("--duration", type=int, default=120, help="durée en secondes (défaut 120)")
        s.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
        s.add_argument("--recovery-timeout", type=int, default=420, help="délai max de rétablissement (s)")
        s.add_argument("--grace", type=int, default=180,
                       help="délai avant de redémarrer un service dépendant hors ligne (s)")
        s.add_argument("--prometheus-url", default=PROMETHEUS_URL)
        s.add_argument("--campaign-id", default="", help="identifiant de campagne (renseigné par run_campaign.py)")
        s.add_argument("--allow-kill", action="store_true", help="memory : autorise une limite < mémoire utilisée")
        s.add_argument("--locust-url", default="http://localhost:8090")
        s.add_argument("--spawn-rate", type=float, default=10, help="spike : utilisateurs créés par seconde")
        s.add_argument("--force", action="store_true", help="ne pas exiger une application saine avant l'incident")
        s.add_argument("--dry-run", action="store_true")
        s.set_defaults(func=cmd_incident)
    c = sub.add_parser("check-clock", help="affiche l'écart d'horloge Windows / Prometheus")
    c.add_argument("--prometheus-url", default=PROMETHEUS_URL)
    c.set_defaults(func=cmd_check_clock)
    r = sub.add_parser("reset")
    r.add_argument("--dry-run", action="store_true")
    r.set_defaults(func=cmd_reset)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
