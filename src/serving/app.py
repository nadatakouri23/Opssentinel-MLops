"""API OpsSentinel : détection d'anomalies en direct à partir de Prometheus.

Lancer :  uvicorn src.serving.app:app --port 8000        (puis http://localhost:8000/docs)

L'API ne reçoit aucune feature : elle lit les mesures dans Prometheus, calcule les features avec le MÊME code que
l'entraînement (src/features, prouvé identique par les tests), puis applique le modèle `champion` du registre MLflow.
Elle ne devine jamais : mesures manquantes ou Prometheus en panne = pas de score, avec la raison.
"""
import logging
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Callable, Optional
import urllib.request
from urllib.parse import urlsplit, urlunsplit

from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, PrivateAttr

from src.features.live import PrometheusError, WINDOW_ROWS, fetch_raw_window, recent_features, window_problem
from src.ingestion.prometheus_queries import STEP
from src.serving.journal import AlarmJournal, DEBUT, FIN
from src.serving.model import LoadedModel, ModelError, load_from_registry
from src.serving.settings import Settings

log = logging.getLogger("opssentinel.api")
NAN = float("nan")
STATUTS = ("ok", "trou_de_mesure", "fenetre_invalide", "features_invalides", "prometheus_indisponible")


# ----------------------------------------------------------------------------- formats de réponse
class Prediction(BaseModel):
    epoch: int = Field(description="Instant évalué (secondes Unix, multiple de 5 s).")
    instant_utc: str = Field(description="Le même instant en date lisible (UTC).")
    mode: str = Field(description="`direct` (maintenant moins le décalage) ou `passe` (paramètre `at`).")
    statut: str = Field(description="`ok`, ou la raison pour laquelle aucun score n'est donné : "
                                    "`trou_de_mesure`, `fenetre_invalide`, `features_invalides`, `prometheus_indisponible`.")
    raison: str = Field(default="", description="Explication en clair quand le statut n'est pas `ok`.")
    score: Optional[float] = Field(default=None, description="Score du modèle à cet instant (plus haut = plus anormal).")
    seuil: Optional[float] = Field(default=None, description="Seuil du modèle (choisi à l'entraînement sur la validation).")
    anomalie: Optional[bool] = Field(default=None, description="Vrai si le score est au-dessus (ou égal au) seuil.")
    alarme: Optional[bool] = Field(default=None, description="Vrai si les k dernières lignes (15 s) sont toutes en anomalie.")
    scores_recents: Optional[list[float]] = Field(default=None, description="Les k derniers scores, du plus ancien au plus récent.")
    k_alarme: Optional[int] = Field(default=None, description="Nombre de lignes consécutives qui déclenchent l'alarme.")
    modele: Optional[dict] = Field(default=None, description="Version et alias du modèle utilisé.")
    series_inconnues: list[str] = Field(default_factory=list, description="Séries Prometheus ignorées (absentes du dataset).")
    _ligne: Optional[object] = PrivateAttr(default=None)   # features de la dernière ligne (jamais dans la réponse) : sert au journal des alarmes


class Contribution(BaseModel):
    feature: str = Field(description="Nom de la feature.")
    contribution: float = Field(description="coefficient × valeur normalisée ; positive = pousse vers l'alarme.")
    valeur_normalisee: float = Field(description="Valeur de la feature, normalisée comme à l'entraînement.")
    coefficient: float = Field(description="Coefficient de la régression logistique.")


class Evenement(BaseModel):
    evenement: str = Field(description="`alarme_debut` ou `alarme_fin`.")
    heure_utc: str = Field(description="Instant évalué (UTC, ISO 8601) : celui que l'on retrouve dans Prometheus et Grafana.")
    epoch: int = Field(description="Le même instant en secondes Unix.")
    score: float = Field(description="Score du modèle à cet instant.")
    seuil: float = Field(description="Seuil du modèle.")
    k_alarme: int = Field(description="Nombre de lignes consécutives au-dessus du seuil qui déclenchent l'alarme.")
    modele: dict = Field(description="Version, alias et algorithme du modèle.")
    image_sha: str = Field(description="Commit de l'image de l'API en service (`dev` si construite en local).")
    contributions: Optional[list[Contribution]] = Field(
        description="Les 5 features qui contribuent le plus au score (régression logistique seulement) ; `null` si le modèle "
                    "n'est pas linéaire : rien n'est inventé.")
    explication: str = Field(description="Méthode de calcul des contributions, ou raison pour laquelle elles manquent.")
    duree_s: Optional[float] = Field(description="Fin d'alarme seulement : durée de l'alarme (secondes).")
    score_max: Optional[float] = Field(description="Fin d'alarme seulement : score le plus haut pendant l'alarme.")


class JournalAlarmes(BaseModel):
    alarme_en_cours: bool = Field(description="Une alarme est active (début vu, fin pas encore vue).")
    journal_depuis_utc: str = Field(description="Début du journal : il est en mémoire et repart de zéro au redémarrage de l'API.")
    nombre: int = Field(description="Nombre d'événements renvoyés.")
    evenements: list[Evenement] = Field(description="Les 50 derniers événements, du plus ancien au plus récent.")


class State:
    """Ce que l'API garde en mémoire : le modèle chargé (ou la raison pour laquelle il ne l'est pas)."""

    def __init__(self):
        self.model: Optional[LoadedModel] = None
        self.error: str = "modèle pas encore chargé"


def _utc(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def predict(model: LoadedModel, settings: Settings, at: Optional[int] = None, now: Optional[float] = None) -> Prediction:
    """Prédiction à un instant : `at` (passé) ou, par défaut, maintenant moins le décalage. Même calcul dans les deux cas."""
    now = time.time() if now is None else now
    if at is None:
        mode, end = "direct", int(now) - settings.lag_s
    else:
        mode, end = "passe", int(at)
    end -= end % STEP
    k = model.k_alarme
    base = dict(epoch=end, instant_utc=_utc(end), mode=mode, k_alarme=k,
                modele={"version": model.version, "alias": model.alias, "algorithme": model.algorithme})
    rows = WINDOW_ROWS + k - 1
    try:
        window, unknown = fetch_raw_window(settings.prometheus_url, end, rows=rows, timeout=settings.timeout_s)
    except PrometheusError as e:
        return Prediction(**base, statut="prometheus_indisponible", raison=str(e))
    problem = window_problem(window, rows)
    if problem:
        return Prediction(**base, statut="trou_de_mesure" if "mesure" in problem else "fenetre_invalide",
                          raison=problem, series_inconnues=unknown)
    X = recent_features(window, k)
    if X[model.features].isna().any().any():
        return Prediction(**base, statut="features_invalides", raison="au moins une feature n'est pas calculable",
                          series_inconnues=unknown)
    scores = model.score(X)
    flags = scores >= model.seuil
    result = Prediction(**base, statut="ok", score=float(scores[-1]), seuil=model.seuil, anomalie=bool(flags[-1]),
                        alarme=bool(flags.all()), scores_recents=[float(s) for s in scores], series_inconnues=unknown)
    result._ligne = X.iloc[-1]
    return result


def public_uri(uri: str) -> str:
    """L'adresse du registre SANS identifiant ni jeton éventuellement placés dans l'URL (jamais exposés par l'API)."""
    parts = urlsplit(uri)
    if not parts.hostname:                      # sqlite:///..., file:... : pas d'identifiant possible
        return uri
    host = parts.hostname + (f":{parts.port}" if parts.port else "")
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def prometheus_ready(url: str, timeout: float = 2.0) -> bool:
    try:
        urllib.request.urlopen(url.rstrip("/") + "/-/ready", timeout=timeout).read()
        return True
    except Exception:  # noqa: BLE001
        return False


# ----------------------------------------------------------------------------- application
def create_app(settings: Optional[Settings] = None, loader: Optional[Callable[[], LoadedModel]] = None) -> FastAPI:
    """`loader` (tests) remplace le chargement depuis le registre MLflow."""
    settings = settings or Settings()
    state = State()
    registry = CollectorRegistry()
    m_pred = Counter("opssentinel_predictions_total", "Prédictions demandées, par statut et mode.", ["statut", "mode"], registry=registry)
    m_dur = Histogram("opssentinel_predict_duration_seconds", "Durée d'une prédiction (lecture Prometheus + calcul).",
                      buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10), registry=registry)
    m_score = Gauge("opssentinel_last_score", "Dernier score calculé en mode direct (NaN : pas de score).", registry=registry)
    m_alarm = Gauge("opssentinel_alarm", "1 si la dernière prédiction directe est en alarme, 0 sinon (NaN : pas de score).", registry=registry)
    m_thr = Gauge("opssentinel_threshold", "Seuil du modèle chargé (NaN : aucun modèle).", registry=registry)
    m_last = Gauge("opssentinel_last_prediction_timestamp_seconds", "Heure (secondes Unix) de la dernière prédiction directe.", registry=registry)
    m_build = Gauge("opssentinel_build_info", "Version de l'image en service (valeur 1, sha du commit en étiquette).",
                    ["image_sha"], registry=registry)
    for g in (m_score, m_alarm, m_thr, m_last):
        g.set(NAN)                       # « pas de donnée » tant qu'aucune prédiction n'a eu lieu
    m_build.labels(settings.image_sha).set(1)
    m_events = Counter("opssentinel_alarm_events_total", "Événements du journal des alarmes, par type (début ou fin).", ["evenement"], registry=registry)
    for kind in (DEBUT, FIN):
        m_events.labels(kind)
    journal = AlarmJournal(image_sha=settings.image_sha, counter=m_events)
    m_http = Counter("opssentinel_http_requests_total", "Requêtes HTTP, par route et code.", ["route", "code"], registry=registry)
    m_info = Gauge("opssentinel_model_info", "Modèle chargé (valeur 1, informations en étiquettes).",
                   ["version", "alias", "algorithme"], registry=registry)

    def record(result: Prediction, duration: float) -> None:
        """Met à jour les métriques après une prédiction (appel à la demande ou prédicteur automatique)."""
        m_dur.observe(duration)
        m_pred.labels(result.statut, result.mode).inc()
        if result.mode == "direct":
            m_last.set(time.time())
            ok = result.statut == "ok"
            m_score.set(result.score if ok else NAN)
            m_alarm.set((1 if result.alarme else 0) if ok else NAN)
            if state.model is not None:
                journal.observe(result, state.model, result._ligne)

    def autopredict(stop: threading.Event) -> None:
        """Une prédiction directe toutes les `autopredict_interval_s` secondes ; ne s'arrête jamais sur une erreur."""
        interval = settings.autopredict_interval_s
        next_run = time.monotonic()
        while not stop.is_set():
            t0 = time.perf_counter()
            try:
                if state.model is not None:
                    record(predict(state.model, settings), time.perf_counter() - t0)
            except Exception:  # noqa: BLE001 - le prédicteur doit survivre à tout
                log.exception("prédiction automatique en échec")
                m_pred.labels("erreur_interne", "direct").inc()
                m_score.set(NAN)
                m_alarm.set(NAN)
            next_run += interval
            now = time.monotonic()
            if next_run < now:                   # prédiction plus longue que l'intervalle : pas de rattrapage en rafale
                next_run = now
            if stop.wait(next_run - now):
                break

    @asynccontextmanager
    async def lifespan(app):
        try:
            state.model = loader() if loader else load_from_registry(settings.tracking_uri, settings.model_name, settings.model_alias)
            state.error = ""
            m_info.labels(state.model.version, state.model.alias, state.model.algorithme).set(1)
            m_thr.set(state.model.seuil)
        except ModelError as e:        # l'API démarre quand même : /health répond 503 et dit pourquoi
            state.model, state.error = None, str(e)
        stop, thread = threading.Event(), None
        if settings.autopredict_interval_s > 0:
            thread = threading.Thread(target=autopredict, args=(stop,), name="autopredict", daemon=True)
            thread.start()
        try:
            yield
        finally:
            stop.set()
            if thread:
                thread.join(timeout=5)

    app = FastAPI(
        title="OpsSentinel",
        description="Détection d'anomalies sur TeaStore en direct, à partir des mesures Prometheus. "
                    "Le calcul est identique à celui de l'entraînement.",
        lifespan=lifespan)
    app.state.state, app.state.settings = state, settings

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)
        route = request.scope.get("route")
        m_http.labels(getattr(route, "path", request.url.path), str(response.status_code)).inc()
        return response

    @app.get("/", include_in_schema=False)
    def racine():
        """La page d'accueil renvoie vers la documentation interactive (Swagger)."""
        return RedirectResponse(url="/docs")

    @app.get("/live", summary="Le processus tourne-t-il ?",
             description="Répond toujours 200 tant que l'API est en vie, même sans modèle ni Prometheus.")
    def live():
        return {"statut": "vivant"}

    @app.get("/health", summary="L'API est-elle prête ?",
             description="200 si le modèle est chargé, 503 sinon. L'état de Prometheus est indiqué dans la réponse "
                         "mais ne change pas le code.")
    def health(response: Response):
        ready = state.model is not None
        if not ready:
            response.status_code = 503
        return {"statut": "pret" if ready else "modele_absent", "modele_charge": ready,
                "modele": {"version": state.model.version, "alias": state.model.alias} if ready else None,
                "erreur": state.error or None,
                "prometheus": "joignable" if prometheus_ready(settings.prometheus_url) else "injoignable"}

    @app.get("/model", summary="Quel modèle est utilisé ?",
             description="Version, seuil, règle d'alarme, commit Git et versions DVC des données d'entraînement.")
    def model_info():
        m = state.model
        if m is None:
            return JSONResponse(status_code=503, content={"statut": "modele_absent", "erreur": state.error})
        keep = ("git_commit", "git_dirty", "dvc_data_raw_md5", "dvc_data_processed_md5", "dataset", "dataset_sha256", "val_pr_auc",
                "migre_depuis")
        return {"nom": settings.model_name, "version": m.version, "alias": m.alias, "algorithme": m.algorithme,
                "registre": public_uri(settings.tracking_uri), "seuil": m.seuil, "score": m.score_kind, "alarme_k_lignes": m.k_alarme, "n_features": len(m.features),
                "lien": {k: m.tags[k] for k in keep if k in m.tags}}

    @app.get("/predict", response_model=Prediction, summary="Score d'anomalie à un instant",
             description="Sans paramètre : maintenant moins 10 s. Avec `at` (secondes Unix) : un instant passé, "
                         "avec exactement le même calcul (démo sur une campagne que Prometheus garde encore, 15 jours). "
                         "Pas de score si des mesures manquent : le `statut` dit pourquoi.",
             responses={503: {"description": "Modèle absent ou Prometheus injoignable."}})
    def predict_route(response: Response,
                      at: Optional[int] = Query(default=None, ge=0, description="Instant passé (secondes Unix). "
                                                                               "Arrondi aux 5 s inférieures.")):
        if state.model is None:
            response.status_code = 503
            return Prediction(epoch=0, instant_utc="", mode="direct", statut="modele_absent", raison=state.error)
        if at is not None and at > time.time():
            return JSONResponse(status_code=422, content={"detail": "`at` est dans le futur."})
        t0 = time.perf_counter()
        result = predict(state.model, settings, at)
        record(result, time.perf_counter() - t0)
        if result.statut == "prometheus_indisponible":
            response.status_code = 503
        return result

    @app.get("/alarmes", response_model=JournalAlarmes, summary="Journal des alarmes",
             description="Les 50 derniers débuts et fins d'alarme (prédictions directes seulement), avec le score, le seuil, "
                         "le modèle, l'image et, pour une régression logistique, les 5 features qui contribuent le plus au score "
                         "(coefficient × valeur normalisée ; `null` pour un modèle non linéaire). Le journal est en mémoire : "
                         "il repart de zéro au redémarrage. Chaque événement est aussi écrit en JSON dans les logs de l'API.")
    def alarmes():
        events = journal.events()
        return JournalAlarmes(alarme_en_cours=journal.active, journal_depuis_utc=journal.since_utc,
                              nombre=len(events), evenements=events)

    @app.get("/metrics", summary="Métriques pour Prometheus / Grafana", include_in_schema=True,
             description="Compteurs, durées, dernier score et état d'alarme, au format texte de Prometheus.")
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
