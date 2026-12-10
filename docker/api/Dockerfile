# Image de l API OpsSentinel (voir README, section « API dans Docker »).
# Construction (depuis la racine du dépôt) :
#   docker build -f docker/api/Dockerfile -t opssentinel-api:dev .
# Étape 1 « builder » : installe les dépendances (requirements.txt uniquement, pas les outils de dev).
# Étape 2 « finale »  : copie l environnement et le code de l API ; aucun outil de compilation, aucune donnée.

FROM python:3.12.10-slim-bookworm AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
WORKDIR /build
COPY requirements.txt .
RUN /opt/venv/bin/pip install -r requirements.txt

FROM python:3.12.10-slim-bookworm
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    OPSSENTINEL_TRACKING_URI=sqlite:////mlruns/mlflow.db
# Utilisateur sans privilèges (jamais root dans le conteneur).
RUN groupadd --system app && useradd --system --gid app --create-home --home-dir /home/app app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src ./src
# Commit de l'image (passé par le CD ; « dev » en construction locale). Placé après la copie du code pour garder le cache.
ARG GIT_SHA=dev
ENV OPSSENTINEL_IMAGE_SHA=${GIT_SHA}
USER app
EXPOSE 8000
# /health répond 503 tant que le modèle n est pas chargé (le chargement prend environ une minute au démarrage).
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
