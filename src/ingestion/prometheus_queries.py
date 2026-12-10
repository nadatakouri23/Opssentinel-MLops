"""Requêtes PromQL des 8 mesures : SOURCE UNIQUE, utilisée par l'export (entraînement) ET par le calcul en direct.

Une ligne toutes les 5 s (comme le scrape de Prometheus). Ne jamais réécrire ces requêtes ailleurs : une
fenêtre ou une agrégation différente donnerait des features différentes de celles de l'entraînement.
"""
STEP = 5  # secondes : pas de l'export = intervalle de scrape de Prometheus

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
