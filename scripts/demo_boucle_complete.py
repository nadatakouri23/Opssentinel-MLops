#!/usr/bin/env python3
"""Démonstration de la boucle complète : vraie panne -> détection par l'API -> alarme Grafana.

Ce script enchaîne un petit scénario (chauffe, puis période normale avant CHAQUE panne) et mesure,
pour chaque panne, l'heure de la première alarme de l'API, le délai de détection et l'état de la
règle Grafana « Alarme active ». Il compte aussi les fausses alarmes des périodes normales.

C'EST UNE DÉMONSTRATION, PAS UNE ÉVALUATION : elle ne sert jamais à entraîner, à régler un seuil
ou à choisir un modèle. Les étiquettes vont dans un fichier séparé (data/demo/<campaign_id>/),
avec un campaign_id « demo-... », jamais lu par build_dataset.py.

  python scripts/demo_boucle_complete.py --dry-run      # affiche le plan et la durée, ne touche à rien
  python scripts/demo_boucle_complete.py --check-only   # seulement les contrôles préalables (aucun incident)
  python scripts/demo_boucle_complete.py                # contrôles, confirmation, puis la démonstration

Prérequis : Docker Desktop, TeaStore, la pile de monitoring (API avec prédicteur automatique),
Locust avec un test en cours (5 à 20 utilisateurs, port 8090). Ne pas mettre l'ordinateur en veille.
Le mot de passe Grafana est saisi (masqué) au lancement, ou lu dans GRAFANA_USER / GRAFANA_PASSWORD ;
il n'est jamais affiché ni écrit. Détails : docs/demo_boucle_complete.md
"""
import argparse
import csv
import ctypes
import getpass
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inject_incident as ii  # noqa: E402  (réutilisé : santé de TeaStore, Locust, horloge, étiquettes)
import check_grafana_modele as cg  # noqa: E402  (réutilisé : lecture de l'état des règles Grafana)

INJECT = Path(__file__).resolve().parent / "inject_incident.py"
DEMO_ROOT = Path("data/demo")          # jamais sous data/raw : build_dataset.py y lit les campagnes
CAMPAIGN_PREFIX = "demo-"
ALARM_RULE = "Alarme active"

# ------------------------------------------------------------------ scénario et durées (secondes)
WARMUP_S = 300          # chauffe sans panne (période exclue)
NORMAL_S = 240          # période normale avant chaque panne
FINAL_S = 180           # période normale finale
EXCLUDE_AFTER_S = 90    # après un rétablissement, la latence met du temps à revenir : non comptée
DETECT_TAIL_S = 60      # une alarme est rattachée à la panne jusqu'à 60 s après la levée
GRAFANA_TAIL_S = 120    # l'alerte Grafana est suivie jusqu'à 120 s après le rétablissement
POLL_S = 5
GRAFANA_POLL_S = 10
RECOVERY_ESTIMATE_S = 60  # pour l'estimation de durée seulement

# La fuite mémoire est en premier : c'est là que la mémoire libre est maximale. Si elle est refusée
# faute de mémoire, elle est sautée et notée, la démonstration continue (comme run_campaign.py).
SCENARIO = [
    {"type": "memory_leak", "service": "recommender", "duration": 180, "value": None},
    {"type": "stop", "service": "recommender", "duration": 90, "value": None},
    {"type": "cpu", "service": "webui", "duration": 120, "value": "0.25"},
    {"type": "spike", "service": "", "duration": 120, "value": "50"},
]

STATE_ORDER = {"inactive": 0, "normal": 0, "pending": 1, "firing": 2}
STATE_FR = {"inactive": "normal", "normal": "normal", "pending": "en attente", "firing": "déclenchée"}


def new_campaign_id(now=None):
    return CAMPAIGN_PREFIX + datetime.fromtimestamp(now or time.time(), timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def plan_duration(scenario=None):
    """Durée prévue (secondes) : chauffe + périodes normales + pannes + rétablissements + période finale."""
    sc = SCENARIO if scenario is None else scenario
    return WARMUP_S + len(sc) * NORMAL_S + sum(i["duration"] for i in sc) + len(sc) * RECOVERY_ESTIMATE_S + FINAL_S + 60


def fmt_dur(seconds):
    seconds = int(round(seconds))
    return f"{seconds // 60} min {seconds % 60:02d} s"


def utc(epoch):
    return ii.utc(epoch) if epoch is not None else ""


# ------------------------------------------------------------------ lecture des métriques de l'API
def metric_value(text, name):
    """Valeur d'une métrique sans étiquette dans le texte Prometheus ; None si absente ou NaN."""
    m = re.search(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+(\S+)\s*$", text, re.M)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    return None if math.isnan(v) else v


def image_sha(text):
    m = re.search(r'^opssentinel_build_info\{[^}]*image_sha="([^"]*)"', text, re.M)
    return m.group(1) if m else None


# ------------------------------------------------------------------ analyse (fonctions pures)
# Un échantillon : {"t": epoch du relevé, "alarm": 1/0/None, "pred": epoch de la prédiction ou None,
#                   "score": float|None, "g_alarme": état Grafana de « Alarme active » ou None, ...}
def runs(samples):
    """Séries d'échantillons consécutifs en alarme : [{'first': i, 'last': i, 'edge': epoch}]."""
    out, cur = [], None
    for i, s in enumerate(samples):
        if s.get("alarm") == 1:
            if cur is None:
                pred = s.get("pred")
                edge = pred if pred is not None and pred <= s["t"] + 1 else s["t"]
                cur = {"first": i, "last": i, "edge": edge}
            cur["last"] = i
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def detect(samples, start, until):
    """Première alarme de l'API apparue entre `start` et `until` (une alarme déjà active avant `start` ne compte pas)."""
    prev = [s for s in samples if s["t"] < start]
    already = bool(prev) and prev[-1].get("alarm") == 1
    for r in runs(samples):
        first_t = samples[r["first"]]["t"]
        if start <= first_t <= until or (start <= r["edge"] <= until):
            return {"detecte": True, "alarme_epoch": r["edge"], "delai_s": max(0.0, r["edge"] - start),
                    "alarme_deja_active": already}
    return {"detecte": False, "alarme_epoch": None, "delai_s": None, "alarme_deja_active": already}


def grafana_window(samples, start, until, key="g_alarme"):
    """Pire état de la règle Grafana dans [start, until] et délai (depuis `start`) avant « firing »."""
    worst, first_firing = None, None
    for s in samples:
        if not (start <= s["t"] <= until) or s.get(key) is None:
            continue
        if worst is None or STATE_ORDER.get(s[key], 0) > STATE_ORDER.get(worst, 0):
            worst = s[key]
        if s[key] == "firing" and first_firing is None:
            first_firing = s["t"]
    return {"pire": worst, "delai_firing_s": None if first_firing is None else max(0.0, first_firing - start)}


def counted_windows(phases):
    """Fenêtres où une alarme est une FAUSSE alarme : périodes normales moins les 90 s après la panne précédente."""
    out = []
    for p in phases:
        if p["kind"] != "normal":
            continue
        a = p["start"] + (EXCLUDE_AFTER_S if p.get("after_incident") else 0)
        if p["end"] > a:
            out.append((a, p["end"]))
    return out


def false_alarms(samples, windows):
    """Séries d'alarme (épisodes) présentes dans les fenêtres comptées ; 'queue' si commencées avant la fenêtre."""
    found = {}
    all_runs = runs(samples)
    for a, b in windows:
        for idx, r in enumerate(all_runs):
            inside = [s for s in samples[r["first"]:r["last"] + 1] if a <= s["t"] < b]
            if inside and idx not in found:
                found[idx] = {"alarme_epoch": r["edge"], "queue": samples[r["first"]]["t"] < a}
    return [found[i] for i in sorted(found)]


def grafana_firing_in(samples, windows, key="g_alarme"):
    return sum(1 for s in samples if s.get(key) == "firing" and any(a <= s["t"] < b for a, b in windows))


def build_report(phases, samples):
    """Rapport structuré à partir des phases (chauffe, normales, pannes) et des échantillons."""
    incidents = []
    for p in (p for p in phases if p["kind"] == "incident"):
        row = {k: p.get(k) for k in ("index", "type", "service", "duration", "value", "status", "side_effects",
                                     "recovery_seconds", "skip")}
        row["start"] = p.get("start")
        if p.get("status") == "sautee":
            row.update(detecte=None, delai_s=None, alarme_epoch=None, alarme_deja_active=None,
                       grafana_pire=None, grafana_delai_firing_s=None)
        else:
            end = p.get("recovered") or p["end"]
            d = detect(samples, p["start"], p["end"] + DETECT_TAIL_S)
            g = grafana_window(samples, p["start"], end + GRAFANA_TAIL_S)
            row.update(detecte=d["detecte"], delai_s=d["delai_s"], alarme_epoch=d["alarme_epoch"],
                       alarme_deja_active=d["alarme_deja_active"], grafana_pire=g["pire"],
                       grafana_delai_firing_s=g["delai_firing_s"])
        incidents.append(row)
    windows = counted_windows(phases)
    fa = false_alarms(samples, windows)
    counted = sum(b - a for a, b in windows)
    return {
        "incidents": incidents,
        "fausses_alarmes": {"nombre": len(fa), "episodes": fa, "duree_comptee_s": counted,
                            "grafana_firing_hors_panne_echantillons": grafana_firing_in(samples, windows)},
        "echantillons": len(samples),
    }


def _cell(v, f="{}"):
    return "—" if v is None else f.format(v)


def render_markdown(report, campaign_id, started, ended, status, image=None, notes=()):
    inc = report["incidents"]
    ran = [i for i in inc if i["status"] != "sautee"]
    det = sum(1 for i in ran if i["detecte"])
    lines = [f"# Démonstration de la boucle complète — {campaign_id}", "",
             "> Démonstration uniquement : ces résultats ne servent ni à entraîner, ni à régler un seuil, "
             "ni à choisir un modèle.", "",
             f"- Début : {utc(started)} UTC ; fin : {utc(ended)} UTC ; état : **{status}**",
             f"- Image de l'API : `{image or 'inconnue'}`",
             f"- Pannes détectées par l'API : **{det} sur {len(ran)}**"
             + (f" ({len(inc) - len(ran)} sautée(s))" if len(inc) != len(ran) else ""), "",
             "## Pannes", "",
             "| # | Type | Service | Début (UTC) | Première alarme (UTC) | Délai | Détectée | Alerte Grafana | Délai avant firing |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i in inc:
        if i["status"] == "sautee":
            lines.append(f"| {i['index']} | {i['type']} | {i['service'] or '—'} | — | — | — | **sautée** "
                         f"(mémoire libre {i['skip'].get('available_mb')} Mo, il en fallait "
                         f"{i['skip'].get('required_mb')} Mo) | — | — |")
            continue
        det_txt = {True: "oui", False: "**non**"}[i["detecte"]]
        if i.get("alarme_deja_active"):
            det_txt += " (alarme déjà active avant)"
        graf = STATE_FR.get(i["grafana_pire"], "—") if i["grafana_pire"] else "—"
        lines.append(f"| {i['index']} | {i['type']} | {i['service'] or '—'} | {utc(i['start'])[11:19]} | "
                     f"{utc(i['alarme_epoch'])[11:19] if i['alarme_epoch'] else '—'} | {_cell(i['delai_s'], '{:.0f} s')} | "
                     f"{det_txt} | {graf} | {_cell(i['grafana_delai_firing_s'], '{:.0f} s')} |")
    fa = report["fausses_alarmes"]
    lines += ["", "## Fausses alarmes (périodes normales)", "",
              f"- Fausses alarmes : **{fa['nombre']}** sur {fmt_dur(fa['duree_comptee_s'])} de période normale comptée "
              f"(chauffe exclue, et {EXCLUDE_AFTER_S} s exclues après chaque rétablissement).",
              f"- Relevés où la règle Grafana « {ALARM_RULE} » était déclenchée hors panne : "
              f"{fa['grafana_firing_hors_panne_echantillons']}."]
    for e in fa["episodes"]:
        lines.append(f"  - alarme à {utc(e['alarme_epoch'])[11:19]} UTC" + (" (commencée avant la fenêtre comptée)" if e["queue"] else ""))
    lines += ["", "## Limites", "",
              "- Le délai est précis à 15 s près : le prédicteur automatique tourne toutes les 15 s et l'heure retenue est celle de la prédiction.",
              f"- {fmt_dur(fa['duree_comptee_s'])} de période normale ne permettent pas de mesurer un taux de fausses alarmes "
              "(référence : docs/examen_final.json).",
              "- La règle Grafana attend 30 s avant de se déclencher et est évaluée toutes les 30 s : "
              "une panne très courte peut finir avant que l'alerte s'allume."]
    lines += [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ déroulement (horloge injectable)
class Clock:
    now = staticmethod(time.time)
    sleep = staticmethod(time.sleep)


def leak_refused(item, rc, row, refusal):
    """Détails du refus si, et seulement si, la fuite a été refusée faute de mémoire ; sinon None."""
    if item["type"] != "memory_leak" or rc != ii.EXIT_NO_MEMORY or row is not None:
        return None
    if not refusal or refusal.get("reason") != "memoire_insuffisante":
        return None
    return refusal


class Demo:
    """Déroule le scénario. `runner(item) -> (rc, label_row, refusal)` et `reset()` sont injectés (tests)."""

    def __init__(self, runner, reset, samples, log=print, clock=Clock, scenario=None):
        self.runner, self.reset, self.samples = runner, reset, samples
        self.log, self.clock = log, clock
        self.scenario = SCENARIO if scenario is None else scenario
        self.phases = []
        self.status = "en cours"
        self.notes = []

    def wait_until(self, t, label):
        last = 0
        while self.clock.now() < t:
            if self.clock.now() - last >= 30:
                self.log(f"{label} : encore {int(t - self.clock.now())} s")
                last = self.clock.now()
            self.clock.sleep(min(POLL_S, max(0.0, t - self.clock.now())))

    def run(self):
        started = self.clock.now()
        normal_since, after_incident = None, False
        try:
            self.log(f"Chauffe de {WARMUP_S // 60} min (période exclue).")
            self.wait_until(started + WARMUP_S, "chauffe")
            self.phases.append({"kind": "warmup", "start": started, "end": self.clock.now()})
            normal_since = self.clock.now()
            for n, item in enumerate(self.scenario, 1):
                self.log(f"Période normale avant la panne {n}.")
                self.wait_until(normal_since + NORMAL_S, "période normale")
                rc, row, refusal = self.runner(item)
                skip = leak_refused(item, rc, row, refusal)
                if skip:
                    self.log(f"Panne {n} SAUTÉE : mémoire libre {skip.get('available_mb')} Mo, il en fallait "
                             f"{skip.get('required_mb')} Mo. La démonstration continue.")
                    self.phases.append({"kind": "incident", "index": n, **{k: item[k] for k in ("type", "service", "duration", "value")},
                                        "status": "sautee", "skip": skip, "start": self.clock.now(), "end": self.clock.now()})
                    self.notes.append(f"Panne {n} ({item['type']}) sautée faute de mémoire libre : rien n'a été injecté.")
                    continue
                if rc != 0 or row is None:
                    raise RuntimeError(f"la panne {n} ({item['type']}) a échoué (code {rc}) : arrêt de sécurité")
                start, restore = float(row["start_epoch"]), float(row["restore_epoch"])
                recovered = float(row["recovered_epoch"]) if row.get("recovered_epoch") else None
                self.phases.append({"kind": "normal", "start": normal_since, "end": start, "after_incident": after_incident})
                self.phases.append({"kind": "incident", "index": n, **{k: item[k] for k in ("type", "service", "duration", "value")},
                                    "status": row["status"], "start": start, "end": restore, "recovered": recovered,
                                    "recovery_seconds": row.get("recovery_seconds"), "side_effects": row.get("side_effects", "")})
                if row["status"] != "ok":
                    raise RuntimeError(f"la panne {n} se termine avec l'état {row['status']} : arrêt de sécurité")
                normal_since, after_incident = (recovered or restore), True
            self.log("Période normale finale.")
            self.wait_until(normal_since + FINAL_S, "période finale")
            self.phases.append({"kind": "normal", "start": normal_since, "end": self.clock.now(), "after_incident": after_incident})
            self.status = "terminée"
        except KeyboardInterrupt:
            self.status = "interrompue (Ctrl+C)"
            self.log("Interruption demandée : remise à la normale.")
        except Exception as exc:  # noqa: BLE001
            self.status = f"arrêtée : {exc}"
            self.log(f"ERREUR : {exc}")
        finally:
            self._close_open_normal(normal_since, after_incident)
            self.reset()
        return self.status

    def _close_open_normal(self, normal_since, after_incident):
        """Garde la période normale en cours (interruption) pour que le rapport partiel reste exact."""
        if normal_since is None or self.status == "terminée":
            return
        if any(p["kind"] == "normal" and p["start"] == normal_since for p in self.phases):
            return
        self.phases.append({"kind": "normal", "start": normal_since, "end": self.clock.now(), "after_incident": after_incident})


# ------------------------------------------------------------------ surveillance en continu
class Monitor(threading.Thread):
    """Relève l'API (alarme, score) toutes les 5 s et les règles Grafana toutes les 10 s ; écrit chronologie.csv."""
    FIELDS = ["utc", "epoch", "alarme", "score", "seuil", "derniere_prediction_epoch",
              "grafana_alarme_active", "grafana_api_indisponible", "grafana_trous_de_mesure"]

    def __init__(self, api_url, grafana_get, csv_path):
        super().__init__(daemon=True)
        self.api_url, self.grafana_get, self.csv_path = api_url, grafana_get, csv_path
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self._samples = []
        self.errors = 0

    def snapshot(self):
        with self.lock:
            return list(self._samples)

    def run(self):
        last_g, g = 0.0, {}
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            while not self.stop_event.is_set():
                t = time.time()
                s = {"t": t, "alarm": None, "score": None, "thr": None, "pred": None,
                     "g_alarme": None, "g_api": None, "g_trous": None}
                try:
                    _, text = ii.http_get(self.api_url.rstrip("/") + "/metrics", timeout=4)
                    a = metric_value(text, "opssentinel_alarm")
                    s.update(alarm=None if a is None else int(a >= 0.5), score=metric_value(text, "opssentinel_last_score"),
                             thr=metric_value(text, "opssentinel_threshold"),
                             pred=metric_value(text, "opssentinel_last_prediction_timestamp_seconds"))
                except Exception:  # noqa: BLE001
                    self.errors += 1
                if t - last_g >= GRAFANA_POLL_S:
                    last_g = t
                    try:
                        g = {n: r.get("state") for n, r in cg.rule_states(self.grafana_get).items()}
                    except Exception:  # noqa: BLE001
                        g = {}
                        self.errors += 1
                s.update(g_alarme=g.get(ALARM_RULE), g_api=g.get("API indisponible"), g_trous=g.get("Trop de trous de mesure"))
                with self.lock:
                    self._samples.append(s)
                w.writerow({"utc": utc(t), "epoch": f"{t:.1f}", "alarme": s["alarm"], "score": s["score"], "seuil": s["thr"],
                            "derniere_prediction_epoch": s["pred"], "grafana_alarme_active": s["g_alarme"],
                            "grafana_api_indisponible": s["g_api"], "grafana_trous_de_mesure": s["g_trous"]})
                f.flush()
                self.stop_event.wait(POLL_S)

    def stop(self):
        self.stop_event.set()
        self.join(timeout=10)


# ------------------------------------------------------------------ contrôles préalables
def host_free_mb():
    """Mémoire physique libre de l'ordinateur (Mo), ou None hors Windows."""
    if os.name != "nt":
        return None

    class MemStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                    ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ave", ctypes.c_ulonglong)]
    st = MemStatus()
    st.length = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return int(st.avail // 1024 ** 2)


def preflight(args, grafana_get):
    """Liste de (nom, ok, détail, bloquant). Aucune écriture, aucun incident."""
    res = []

    def add(name, ok, detail, blocking=True):
        res.append((name, bool(ok), detail, blocking))

    try:
        status = ii.read_status()
        bad = ii.not_ready(status) if status is not None else list(ii.READY)
        add("TeaStore sain", status is not None and not bad and ii.shop_ok(),
            "5 services OK et boutique en 200" if status is not None and not bad else f"page Status injoignable ou services pas prêts : {bad}")
    except Exception as exc:  # noqa: BLE001
        add("TeaStore sain", False, str(exc))
    try:
        state, users = ii.locust_current(args.locust_url)
        add("Locust en cours", 5 <= users <= 20, f"{state}, {users} utilisateurs (attendu : de 5 à 20, idéalement 10)")
    except RuntimeError as exc:
        add("Locust en cours", False, str(exc))
    metrics = ""
    try:
        _, health = ii.http_get(args.api_url.rstrip("/") + "/health")
        h = json.loads(health)
        add("API healthy", h.get("statut") == "pret" and h.get("modele_charge"), f"statut={h.get('statut')}, modèle={h.get('modele')}")
        _, metrics = ii.http_get(args.api_url.rstrip("/") + "/metrics")
        age = time.time() - (metric_value(metrics, "opssentinel_last_prediction_timestamp_seconds") or 0)
        add("Prédicteur automatique actif", age < 60, f"dernière prédiction il y a {age:.0f} s")
        add("L'API calcule de vrais scores", metric_value(metrics, "opssentinel_alarm") is not None,
            "alarme définie" if metric_value(metrics, "opssentinel_alarm") is not None
            else "pas de score (trou de mesure) : attendre quelques minutes après TeaStore et Locust")
        sha = image_sha(metrics)
        add("Image de l'API issue du CD", sha not in (None, "dev"), f"image_sha={sha}", blocking=False)
    except Exception as exc:  # noqa: BLE001
        add("API healthy", False, f"API injoignable ({exc})")
    try:
        q = urllib.parse.urlencode({"query": 'up{job="opssentinel-api"}'})
        _, body = ii.http_get(args.prometheus_url.rstrip("/") + "/api/v1/query?" + q)
        vals = json.loads(body)["data"]["result"]
        add("Cible Prometheus opssentinel-api UP", bool(vals) and vals[0]["value"][1] == "1", f"résultat : {[v['value'][1] for v in vals]}")
    except Exception as exc:  # noqa: BLE001
        add("Cible Prometheus opssentinel-api UP", False, str(exc))
    try:
        off = ii.clock_offset(args.prometheus_url)
        add("Horloge alignée avec Prometheus", abs(off) <= ii.MAX_CLOCK_OFFSET_S, f"écart {off:+.1f} s (max {ii.MAX_CLOCK_OFFSET_S:.0f} s)")
    except Exception as exc:  # noqa: BLE001
        add("Horloge alignée avec Prometheus", False, str(exc))
    try:
        cid = ii.container_id("webui", False)
        vm = ii.vm_available_mb(cid)
        add(f"Mémoire libre dans la VM Docker ≥ {args.min_vm_mb} Mo", vm >= args.min_vm_mb, f"{vm} Mo disponibles")
        need = ii.LEAK_MIN_FREE_MB + 600
        add(f"Mémoire pour la fuite (≥ {need} Mo)", vm >= need,
            f"{vm} Mo disponibles" + ("" if vm >= need else " : la fuite sera sautée"), blocking=False)
    except Exception as exc:  # noqa: BLE001
        add("Mémoire libre dans la VM Docker", False, str(exc))
    free = host_free_mb()
    add(f"Mémoire libre de l'ordinateur ≥ {args.min_host_mb} Mo", free is None or free >= args.min_host_mb,
        "non mesurable" if free is None else f"{free} Mo libres")
    try:
        states = cg.rule_states(grafana_get)
        add(f"Grafana : règle « {ALARM_RULE} » chargée", ALARM_RULE in states, f"état actuel : {states.get(ALARM_RULE, {}).get('state')}")
    except Exception as exc:  # noqa: BLE001
        add(f"Grafana : règle « {ALARM_RULE} » chargée", False, f"Grafana injoignable ou accès refusé ({exc})")
    add("Aucun incident resté en cours", not ii.STATE_FILE.exists(), "pas de .incident_state.json" if not ii.STATE_FILE.exists()
        else f"{ii.STATE_FILE} existe : lancer `python scripts/inject_incident.py reset`")
    return res


# ------------------------------------------------------------------ exécution réelle
def make_runner(labels, campaign_id, outdir):
    refusal_file = outdir / "refusal.json"

    def runner(item):
        cmd = [sys.executable, str(INJECT), item["type"], "--duration", str(item["duration"]),
               "--labels", str(labels), "--campaign-id", campaign_id]
        if item["service"]:
            cmd += ["--service", item["service"]]
        if item["value"] is not None:
            cmd += ["--value", str(item["value"])]
        if item["type"] == "memory_leak":
            refusal_file.unlink(missing_ok=True)
            cmd += ["--refusal-file", str(refusal_file)]
        since = time.time()
        log(f"Panne : {item['type']} {item['service'] or ''} ({item['duration']} s)")
        rc = subprocess.run(cmd, cwd=ROOT).returncode
        row = None
        if Path(labels).exists():
            with Path(labels).open(encoding="utf-8", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r.get("campaign_id") == campaign_id and int(r["start_epoch"]) >= since - 2]
            row = rows[-1] if rows else None
        refusal = None
        if rc == ii.EXIT_NO_MEMORY and refusal_file.exists():
            try:
                refusal = json.loads(refusal_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                refusal = None
        return rc, row, refusal
    return runner


def log(msg):
    print(f"[{ii.utc(time.time())}] {msg}", flush=True)


def reset_all():
    log("Remise à la normale (reset)...")
    subprocess.run([sys.executable, str(INJECT), "reset"], cwd=ROOT)


def print_plan(campaign_id):
    print(f"Démonstration {campaign_id}")
    print(f"  chauffe {WARMUP_S // 60} min, puis {NORMAL_S // 60} min de période normale avant chaque panne :")
    for n, i in enumerate(SCENARIO, 1):
        print(f"  {n}. {i['type']:11s} {i['service'] or '(trafic)':12s} {i['duration']:4d} s  valeur={i['value'] or 'défaut'}")
    print(f"  période normale finale {FINAL_S // 60} min")
    print(f"  durée prévue : environ {fmt_dur(plan_duration())} (maximum possible : un rétablissement lent ajoute jusqu'à 7 min)")
    print(f"  fichiers : {DEMO_ROOT.as_posix()}/{campaign_id}/ (incident_labels.csv, chronologie.csv, resultats.json, rapport.md, periode_demo.json)")


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="affiche le plan et la durée, ne touche à rien")
    ap.add_argument("--check-only", action="store_true", help="contrôles préalables uniquement, aucun incident")
    ap.add_argument("--api-url", default="http://localhost:8000")
    ap.add_argument("--prometheus-url", default="http://localhost:9090")
    ap.add_argument("--grafana-url", default="http://localhost:3001")
    ap.add_argument("--locust-url", default="http://localhost:8090")
    ap.add_argument("--min-vm-mb", type=int, default=1500, help="mémoire disponible minimale dans la VM Docker (Mo)")
    ap.add_argument("--min-host-mb", type=int, default=1000, help="mémoire libre minimale de l'ordinateur (Mo)")
    args = ap.parse_args()
    os.chdir(ROOT)

    campaign_id = new_campaign_id()
    print_plan(campaign_id)
    if args.dry_run:
        return 0
    if not sys.stdin.isatty():
        sys.exit("Terminal interactif requis (saisie du mot de passe Grafana et confirmation).")

    user = os.environ.get("GRAFANA_USER") or (input("Utilisateur Grafana [admin] : ").strip() or "admin")
    password = os.environ.get("GRAFANA_PASSWORD") or getpass.getpass("Mot de passe Grafana (saisie masquée) : ")
    grafana_get = cg.make_getter(args.grafana_url, user, password)

    print("\nContrôles préalables :")
    checks = preflight(args, grafana_get)
    blocked = False
    for name, ok, detail, blocking in checks:
        print(f"  {'OK    ' if ok else ('ÉCHEC ' if blocking else 'ALERTE')} {name} — {detail}")
        blocked = blocked or (not ok and blocking)
    if blocked:
        sys.exit("\nUn contrôle bloquant a échoué : la démonstration ne démarre pas. Rien n'a été touché.")
    if args.check_only:
        print("\nTous les contrôles bloquants sont OK (aucun incident lancé).")
        return 0

    answer = input("\nLes pannes seront RÉELLES (arrêt/ralentissement de services TeaStore, fuite mémoire, pic de trafic). Tape OUI pour démarrer : ")
    if answer.strip() != "OUI":
        sys.exit("Non confirmé : rien n'a été lancé.")

    outdir = DEMO_ROOT / campaign_id
    outdir.mkdir(parents=True, exist_ok=False)
    labels = outdir / "incident_labels.csv"
    started = time.time()
    try:
        _, metrics = ii.http_get(args.api_url.rstrip("/") + "/metrics")
        image = image_sha(metrics)
    except Exception:  # noqa: BLE001
        image = None
    monitor = Monitor(args.api_url, grafana_get, outdir / "chronologie.csv")
    monitor.start()
    demo = Demo(make_runner(labels, campaign_id, outdir), reset_all, monitor.snapshot, log=log)
    try:
        demo.run()
    finally:
        ended = time.time()
        monitor.stop()
        samples = monitor.snapshot()
        report = build_report(demo.phases, samples)
        notes = list(demo.notes)
        if monitor.errors:
            notes.append(f"{monitor.errors} relevé(s) de l'API ou de Grafana ont échoué pendant la démonstration.")
        (outdir / "resultats.json").write_text(json.dumps(
            {"campaign_id": campaign_id, "statut": demo.status, "debut_epoch": started, "fin_epoch": ended,
             "image_sha": image, "phases": demo.phases, **report}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (outdir / "periode_demo.json").write_text(json.dumps(
            {"campaign_id": campaign_id, "a_exclure_de_tout_entrainement": True,
             "debut_utc": utc(started), "debut_epoch": int(started), "fin_utc": utc(ended), "fin_epoch": int(ended),
             "raison": "démonstration : pannes injectées pour montrer la chaîne, jamais pour entraîner ni régler"},
            ensure_ascii=False, indent=2), encoding="utf-8")
        md = render_markdown(report, campaign_id, started, ended, demo.status, image, notes)
        (outdir / "rapport.md").write_text(md, encoding="utf-8")
        print("\n" + md)
        print(f"Fichiers dans {outdir}")
    return 0 if demo.status == "terminée" else 1


if __name__ == "__main__":
    sys.exit(main())
