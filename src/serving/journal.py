"""Journal des alarmes : un événement au début et à la fin de chaque alarme, en mémoire et dans les logs.

Chaque événement est une ligne JSON sur la sortie standard (`docker logs`) et reste dans un tampon des 50 derniers
événements (perdu au redémarrage), servi par `GET /alarmes`. Il ne contient AUCUNE donnée sensible : des nombres, des noms
de features, la version du modèle et le sha de l'image. Il ne règle rien : il observe les prédictions déjà calculées.

Règles :
  - seules les prédictions en mode `direct` avec un score (statut `ok`) comptent ; le mode `passe` n'y touche jamais ;
  - début = première prédiction `ok` en alarme ; fin = première prédiction `ok` sans alarme ;
  - un trou de mesure (pas de score) ne termine pas l'alarme : on ne sait pas ce qui se passe, on n'invente pas de fin ;
  - une prédiction plus ancienne que la dernière déjà vue est ignorée (deux prédictions concurrentes).
"""
import json
import logging
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Optional

LOGGER_NAME = "opssentinel.alarmes"
MAX_EVENTS = 50
DEBUT, FIN = "alarme_debut", "alarme_fin"


def configure_logger() -> logging.Logger:
    """Logger dédié, une ligne JSON par événement sur la sortie standard (une seule fois, même si appelé plusieurs fois).

    Sans ce réglage explicite, uvicorn ne montrerait pas ces lignes dans `docker logs`.
    """
    logger = logging.getLogger(LOGGER_NAME)
    if not any(getattr(h, "_opssentinel", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._opssentinel = True
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def iso_utc(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AlarmJournal:
    def __init__(self, image_sha: str = "dev", counter=None, logger: Optional[logging.Logger] = None, maxlen: int = MAX_EVENTS):
        self.image_sha, self.counter = image_sha, counter
        self.logger = logger or configure_logger()
        self.since_utc = iso_utc(datetime.now(timezone.utc).timestamp())
        self._events = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._active = False
        self._start_epoch = 0
        self._score_max = 0.0
        self._last_epoch = -1

    @property
    def active(self) -> bool:
        return self._active

    def events(self) -> list:
        with self._lock:
            return list(self._events)

    def observe(self, result, model, ligne=None) -> Optional[dict]:
        """Examine une prédiction ; retourne l'événement écrit (début ou fin d'alarme) ou None."""
        if result.mode != "direct" or result.statut != "ok" or result.alarme is None:
            return None
        with self._lock:
            if result.epoch < self._last_epoch:
                return None
            self._last_epoch = result.epoch
            if result.alarme and not self._active:
                self._active, self._start_epoch, self._score_max = True, result.epoch, result.score
                kind = DEBUT
            elif result.alarme:
                self._score_max = max(self._score_max, result.score)
                return None
            elif self._active:
                self._active = False
                kind = FIN
            else:
                return None
            if ligne is not None:
                why = model.expliquer(ligne)
            else:
                why = {"contributions": None, "explication": "contributions non calculées : features de cet instant indisponibles"}
            event = {"evenement": kind, "heure_utc": iso_utc(result.epoch), "epoch": result.epoch,
                     "score": result.score, "seuil": result.seuil, "k_alarme": result.k_alarme,
                     "modele": {"version": model.version, "alias": model.alias, "algorithme": model.algorithme},
                     "image_sha": self.image_sha,
                     "contributions": why["contributions"], "explication": why["explication"],
                     "duree_s": result.epoch - self._start_epoch if kind == FIN else None,
                     "score_max": self._score_max if kind == FIN else None}
            self._events.append(event)
            if self.counter is not None:
                self.counter.labels(kind).inc()
            self.logger.info(json.dumps(event, ensure_ascii=False))
            return event
