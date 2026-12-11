"""Service de détection de dérive : calcule régulièrement la part de features en dérive et l'expose à Prometheus.

Tourne chez toi (conteneur `drift` du compose de monitoring) : GitHub Actions ne peut pas joindre ton Prometheus local, et
aucun jeton n'est nécessaire. La dérive RECOMMANDE, elle ne déclenche rien toute seule : réentraîner sur les mêmes données ne
changerait rien, il faut d'abord de nouvelles données étiquetées (voir docs/derive.md).

Toutes les 15 min : lit les 60 dernières minutes dans Prometheus, retire les périodes d'alarme (journal de l'API), compare à la
référence (lignes normales du train de dataset_v2) avec Evidently, écrit un rapport HTML et `derniere_recommandation.json`.
Pas assez de données ou Prometheus en panne : aucun chiffre inventé, la part de dérive passe à NaN et le motif est compté.
"""
import gzip
import json
import logging
import math
import os
import signal
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
from prometheus_client import CollectorRegistry, Counter, Gauge, start_http_server

from src.monitoring.drift_data import (MIN_ROWS, SHARE_THRESHOLD, exclude_alarm_periods, fetch_current_rows,
                                       min_drifted_features)

log = logging.getLogger("opssentinel.derive")
NAN = float("nan")
STATUTS = ("ok", "donnees_insuffisantes", "prometheus_indisponible", "erreur_interne")
# Un rapport Evidently à 63 features pèse environ 7,7 Mo (1,7 Mo compressé). `latest.html` est réécrit à chaque calcul ; une archive
# compressée n'est gardée que si une dérive est détectée ou une fois par heure, au plus KEEP_REPORTS archives et KEEP_DAYS jours.
KEEP_REPORTS = 150
KEEP_DAYS = 30
ARCHIVE_EVERY_S = 3600


def make_metrics(registry: CollectorRegistry) -> dict:
    return {
        "share": Gauge("opssentinel_drift_share", "Part des features en dérive (0 à 1) ; NaN si le dernier calcul est impossible.", registry=registry),
        "drifted": Gauge("opssentinel_drift_features", "Nombre de features en dérive au dernier calcul.", registry=registry),
        "total": Gauge("opssentinel_drift_features_total", "Nombre de features surveillées (celles du modèle).", registry=registry),
        "rows": Gauge("opssentinel_drift_rows_current", "Lignes récentes utilisées au dernier calcul (hors périodes d'alarme).", registry=registry),
        "last": Gauge("opssentinel_drift_last_run_timestamp_seconds", "Heure (secondes Unix) du dernier calcul réussi.", registry=registry),
        "runs": Counter("opssentinel_drift_runs_total", "Calculs de dérive, par statut.", ["statut"], registry=registry),
    }


def init_metrics(m: dict, n_features: int) -> None:
    for g in (m["share"], m["drifted"], m["rows"], m["last"]):
        g.set(NAN)
    m["total"].set(n_features)
    for s in STATUTS:
        m["runs"].labels(s)


def utc_stamp(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def prune_reports(folder: Path, now: float, keep: int = KEEP_REPORTS, days: int = KEEP_DAYS) -> int:
    """Supprime les vieilles archives `derive_*.html.gz` (plus de `days` jours, ou au-delà des `keep` plus récentes)."""
    files = sorted(folder.glob("derive_*.html.gz"), key=lambda p: p.name, reverse=True)   # le nom contient la date : la plus récente d'abord
    drop = files[keep:] + [p for p in files[:keep] if now - p.stat().st_mtime > days * 86400]
    for p in set(drop):
        p.unlink(missing_ok=True)
    return len(set(drop))


def recommendation(result, now: float, threshold_features: int, report_name: Optional[str], events_used: bool) -> dict:
    drift = bool(result.derive)
    text = ("Dérive détectée : les données récentes ne ressemblent plus à celles de l'entraînement. Réentraîner sur les mêmes "
            "données ne changerait rien : voir docs/derive.md (nouvelle campagne étiquetée, dataset_v4, pipeline ML). "
            "Rien n'est lancé automatiquement." if drift else
            "Pas de dérive au seuil choisi." if result.statut == "ok" else f"Calcul impossible : {result.raison}")
    return {"calcul_utc": datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds"), "statut": result.statut,
            "raison": result.raison, "derive_detectee": drift, "part_en_derive": None if result.share is None else round(result.share, 4),
            "features_en_derive": result.n_drifted, "features_total": result.n_features,
            "seuil_part": SHARE_THRESHOLD, "seuil_features": threshold_features,
            "liste_features_en_derive": result.drifted, "lignes_recentes": result.rows_current,
            "lignes_reference": result.rows_reference, "alarmes_exclues": events_used, "rapport": report_name,
            "recommandation": text}


class DriftRunner:
    """Un calcul de dérive. Les accès au monde extérieur sont injectés (tests)."""

    def __init__(self, features: list, reference: pd.DataFrame, reports_dir: Path, metrics: dict,
                 fetch_rows: Callable, fetch_events: Callable, compute: Callable, clock: Callable = time.time):
        self.features, self.reference, self.reports_dir, self.m = features, reference, Path(reports_dir), metrics
        self.fetch_rows, self.fetch_events, self.compute, self.clock = fetch_rows, fetch_events, compute, clock
        self.threshold_features = min_drifted_features(len(features))

    def run_once(self):
        from src.monitoring.drift import DriftResult   # import tardif : Evidently n'est chargé que si on calcule vraiment
        now = self.clock()
        events_used = True
        try:
            rows = self.fetch_rows(self.features, now)
        except Exception as exc:  # noqa: BLE001 - Prometheus injoignable, requête refusée, etc.
            return self._finish(DriftResult(statut="prometheus_indisponible", raison=f"lecture des mesures impossible : {exc}",
                                            n_features=len(self.features)), now, None, False)
        try:
            events = self.fetch_events()
        except Exception:  # noqa: BLE001
            events, events_used = [], False       # on le dit : les périodes d'alarme n'ont pas pu être écartées
        rows = exclude_alarm_periods(rows, events, now=now)
        if len(rows) < MIN_ROWS:
            return self._finish(DriftResult(statut="donnees_insuffisantes", n_features=len(self.features), rows_current=len(rows),
                                            rows_reference=len(self.reference),
                                            raison=f"{len(rows)} lignes récentes exploitables (minimum {MIN_ROWS})"), now, None, events_used)
        latest = self.reports_dir / "latest.html"
        try:
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            result = self.compute(self.reference, rows, self.features, report_path=latest)
        except Exception as exc:  # noqa: BLE001
            log.exception("calcul de dérive en échec")
            return self._finish(DriftResult(statut="erreur_interne", raison=f"{type(exc).__name__}: {exc}", n_features=len(self.features)),
                                now, None, events_used)
        return self._finish(result, now, self._archive(result, latest, now), events_used)

    def _archive(self, result, latest: Path, now: float) -> Optional[str]:
        """Archive compressée du rapport : si une dérive est détectée, ou si la dernière archive date de plus d'une heure."""
        if not latest.exists():
            return None
        archives = sorted(self.reports_dir.glob("derive_*.html.gz"), key=lambda p: p.name)
        recent = bool(archives) and now - archives[-1].stat().st_mtime < ARCHIVE_EVERY_S
        if not result.derive and recent:
            return "latest.html"
        target = self.reports_dir / f"derive_{utc_stamp(now)}.html.gz"
        with gzip.open(target, "wb", compresslevel=6) as f:
            f.write(latest.read_bytes())
        return target.name

    def _finish(self, result, now, report_name, events_used):
        m = self.m
        m["runs"].labels(result.statut).inc()
        if result.statut == "ok":
            m["share"].set(result.share); m["drifted"].set(result.n_drifted); m["last"].set(now)
        else:
            m["share"].set(NAN); m["drifted"].set(NAN)
        m["rows"].set(result.rows_current if result.rows_current is not None else NAN)
        try:
            self.reports_dir.mkdir(parents=True, exist_ok=True)
            reco = recommendation(result, now, self.threshold_features, report_name, events_used)
            (self.reports_dir / "derniere_recommandation.json").write_text(json.dumps(reco, ensure_ascii=False, indent=2), encoding="utf-8")
            prune_reports(self.reports_dir, now)
        except OSError:
            log.exception("écriture de la recommandation impossible")
        log.info("dérive : %s, part=%s, %s/%s features, %s lignes", result.statut, result.share, result.n_drifted,
                 result.n_features, result.rows_current)
        return result


def events_from_api(api_url: str, timeout: float = 5.0) -> list:
    with urllib.request.urlopen(api_url.rstrip("/") + "/alarmes", timeout=timeout) as r:
        return json.load(r)["evenements"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from src.monitoring.drift import compute_drift
    prom = os.environ.get("PROMETHEUS_URL", "http://localhost:9090")
    api = os.environ.get("API_URL", "http://localhost:8000")
    reports = Path(os.environ.get("REPORTS_DIR", "reports/drift"))
    ref_dir = Path(os.environ.get("REFERENCE_DIR", str(reports / "reference")))
    interval = float(os.environ.get("INTERVAL_S", "900"))
    port = int(os.environ.get("PORT", "9650"))
    meta = json.loads((ref_dir / "reference.meta.json").read_text(encoding="utf-8"))
    reference = pd.read_parquet(ref_dir / "reference.parquet")
    features = meta["features"]
    registry = CollectorRegistry()
    metrics = make_metrics(registry)
    init_metrics(metrics, len(features))
    runner = DriftRunner(features, reference, reports, metrics,
                         fetch_rows=lambda feats, now: fetch_current_rows(prom, feats, now=now),
                         fetch_events=lambda: events_from_api(api), compute=compute_drift)
    start_http_server(port, registry=registry)
    log.info("service de dérive démarré : %d features, référence %d lignes (modèle v%s), seuil %d features, port %d",
             len(features), len(reference), meta["modele"]["version"], runner.threshold_features, port)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    while not stop.is_set():
        t0 = time.monotonic()
        runner.run_once()
        stop.wait(max(1.0, interval - (time.monotonic() - t0)))


if __name__ == "__main__":
    main()
