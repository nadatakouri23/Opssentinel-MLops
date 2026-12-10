"""Noms des colonnes : mesures brutes de l'export Prometheus -> noms courts du dataset (cpu_webui, lat95_product...).

SOURCE UNIQUE : utilisée par scripts/build_dataset.py (entraînement) et par le calcul en direct
(src/features/live.py). Seuls les NOMS changent, jamais les valeurs ni les unités.
"""
MEASURE_NAMES = {
    "cpu_cores": "cpu",                       # cœurs
    "memory_working_set_bytes": "mem",        # octets
    "net_rx_bytes_per_s": "net_in",           # octets/s
    "net_tx_bytes_per_s": "net_out",          # octets/s
    "locust_rps": "rps",                      # requêtes/s
    "locust_errors_per_s": "err",             # erreurs/s
    "locust_latency_p50_s": "lat50",          # secondes
    "locust_latency_p95_s": "lat95",          # secondes
}
SERVICES = {"auth", "db", "image", "persistence", "recommender", "registry", "webui"}
PAGE_NAMES = {
    "/tools.descartes.teastore.webui/": "home",
    "/tools.descartes.teastore.webui/login": "login_page",
    "/loginAction [connexion]": "login",
    "/tools.descartes.teastore.webui/loginAction?logout=": "logout",
    "/tools.descartes.teastore.webui/profile": "profile",
    "/category": "category",
    "/product": "product",
    "/cartAction [ajout panier]": "cart_add",
    "/cartAction [achat]": "checkout",
}


def short_name(col: str) -> str:
    """Ancien nom -> nom court. Lève ValueError si le nom n'est pas connu (jamais de renommage au hasard)."""
    measure, _, what = col.partition("__")
    if measure not in MEASURE_NAMES:
        raise ValueError(f"Mesure inconnue pour le renommage : {col}")
    if measure.startswith("locust_"):
        if what not in PAGE_NAMES:
            raise ValueError(f"Page inconnue pour le renommage : {col}")
        return f"{MEASURE_NAMES[measure]}_{PAGE_NAMES[what]}"
    if what not in SERVICES:
        raise ValueError(f"Service inconnu pour le renommage : {col}")
    return f"{MEASURE_NAMES[measure]}_{what}"


def raw_to_short() -> dict:
    """Les 64 colonnes brutes attendues (`cpu_cores__webui`...) -> nom court."""
    raw = [f"{m}__{s}" for m in ("cpu_cores", "memory_working_set_bytes", "net_rx_bytes_per_s", "net_tx_bytes_per_s")
           for s in sorted(SERVICES)]
    raw += [f"{m}__{p}" for m in ("locust_rps", "locust_errors_per_s", "locust_latency_p50_s", "locust_latency_p95_s")
            for p in sorted(PAGE_NAMES)]
    return {c: short_name(c) for c in raw}
