# Image du service de dérive OpsSentinel (voir docs/derive.md).
# Construction (depuis la racine du dépôt) :
#   docker build -f docker/drift/Dockerfile -t opssentinel-drift:local .
# Image SÉPARÉE de l'API : Evidently n'est pas encore compatible avec pandas 3 (celui de l'API) ; elle a donc son propre
# environnement (requirements-drift.txt, pandas 2.x) et n'alourdit pas l'image de l'API publiée sur GHCR.

FROM python:3.12.10-slim-bookworm AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
WORKDIR /build
COPY requirements-drift.txt .
RUN /opt/venv/bin/pip install -r requirements-drift.txt

FROM python:3.12.10-slim-bookworm
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
# Utilisateur sans privilèges (jamais root dans le conteneur).
RUN groupadd --system app && useradd --system --gid app --create-home --home-dir /home/app app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src ./src
USER app
EXPOSE 9650
# Les métriques répondent dès le démarrage (valeurs NaN tant qu'aucun calcul n'a eu lieu).
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9650/metrics', timeout=4)"
CMD ["python", "-m", "src.monitoring.drift_service"]
