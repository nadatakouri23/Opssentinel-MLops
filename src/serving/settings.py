"""Réglages de l'API, modifiables par variables d'environnement (préfixe OPSSENTINEL_), utile pour Docker."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPSSENTINEL_")

    prometheus_url: str = "http://localhost:9090"
    tracking_uri: str = "sqlite:///mlruns/mlflow.db"       # registre MLflow (fichier local)
    model_name: str = "opssentinel-anomaly-detector"
    model_alias: str = "champion"
    lag_s: int = 10              # décalage avant « maintenant » : les dernières mesures ne sont pas encore toutes arrivées
    timeout_s: float = 10.0      # délai maximal d'une requête vers Prometheus
    autopredict_interval_s: float = 0.0   # > 0 : l'API prédit seule en mode direct à cet intervalle (15 s = une fois chaque ligne de 5 s)
    image_sha: str = "dev"                # commit de l'image (argument de construction GIT_SHA, voir Dockerfile et CD)
