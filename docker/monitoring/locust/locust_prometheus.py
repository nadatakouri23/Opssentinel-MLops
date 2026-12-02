"""Plugin Locust : expose chaque requête sous forme de métriques Prometheus.

Il ne modifie pas le locustfile de TeaStore : on le charge EN PLUS avec
    locust -f docker/teastore/locust/locustfile.py,docker/monitoring/locust/locust_prometheus.py --web-port 8090

Métriques exposées sur http://0.0.0.0:9646/metrics :
  - locust_requests_total{method,name,status}          compteur ("ok" ou "error")
  - locust_request_duration_seconds{method,name}       histogramme de latence (secondes)
"""
from locust import events
from prometheus_client import Counter, Histogram, start_http_server

PORT = 9646

REQUESTS = Counter(
    "locust_requests_total", "Requêtes Locust", ["method", "name", "status"]
)
DURATION = Histogram(
    "locust_request_duration_seconds",
    "Latence des requêtes Locust (secondes)",
    ["method", "name"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 10, 30),
)


@events.init.add_listener
def _start_exporter(environment, **_kwargs):
    # Un seul processus Locust (pas de mode distribué) : un seul serveur HTTP.
    try:
        start_http_server(PORT)
    except OSError as exc:
        print(f"[locust_prometheus] port {PORT} indisponible : {exc}")


@events.request.add_listener
def _on_request(request_type, name, response_time, exception=None, **_kwargs):
    # response_time est en millisecondes dans Locust
    DURATION.labels(request_type, name).observe((response_time or 0) / 1000.0)
    REQUESTS.labels(request_type, name, "error" if exception else "ok").inc()
