"""Chargement du modèle depuis le registre MLflow et calcul du score (sans aucun réglage).

La liste des features, le seuil, le type de score et la règle d'alarme viennent des métadonnées enregistrées avec
le modèle (`config.json`) : l'API ne les connaît pas « en dur », elle ne peut donc pas diverger de l'entraînement.
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.features.live import RAW_COLUMNS, WINDOW_ROWS, window_features

SCORE_KINDS = ("decision_function", "predict_proba[:, 1]")


class ModelError(RuntimeError):
    """Le modèle ne peut pas être utilisé (absent, illisible ou incompatible avec le calcul en direct)."""


@dataclass
class LoadedModel:
    pipe: object
    features: list
    seuil: float
    score_kind: str
    k_alarme: int
    version: str = "?"
    alias: str = "?"
    algorithme: str = "?"
    tags: dict = field(default_factory=dict)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Score de chaque ligne de X (mêmes colonnes, même ordre que l'entraînement). Plus haut = plus anormal."""
        X = X[self.features]
        if self.score_kind == "decision_function":
            return np.asarray(self.pipe.decision_function(X), dtype=float)
        return np.asarray(self.pipe.predict_proba(X)[:, 1], dtype=float)


def live_feature_names() -> list:
    """Noms des features que le calcul en direct sait produire (calculés sur une fenêtre factice)."""
    n = WINDOW_ROWS
    fake = pd.DataFrame({"epoch": 1_800_000_000 + 5 * np.arange(n, dtype="int64"), **{c: np.ones(n) for c in RAW_COLUMNS}})
    return list(window_features(fake).index)


def check_config(config: dict) -> None:
    """Refuse un modèle dont la configuration est incomplète ou incompatible avec le calcul en direct."""
    missing = [k for k in ("features", "seuil", "score", "alarme_k_lignes") if k not in config]
    if missing:
        raise ModelError(f"configuration du modèle incomplète : {missing}")
    if config["score"] not in SCORE_KINDS:
        raise ModelError(f"type de score inconnu : {config['score']!r}")
    unknown = sorted(set(config["features"]) - set(live_feature_names()))
    if unknown:
        raise ModelError(f"le modèle attend des features que le calcul en direct ne produit pas : {unknown[:5]}")


def load_from_registry(tracking_uri: str, name: str, alias: str) -> LoadedModel:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient
    try:
        mlflow.set_tracking_uri(tracking_uri)
        uri = f"models:/{name}@{alias}"
        mv = MlflowClient().get_model_version_by_alias(name, alias)
        config = dict(mlflow.models.get_model_info(uri).metadata or {})
        check_config(config)
        pipe = mlflow.sklearn.load_model(uri)
    except ModelError:
        raise
    except Exception as e:  # noqa: BLE001 - toute panne de chargement est signalée de la même façon
        raise ModelError(f"chargement impossible de {name}@{alias} : {type(e).__name__}: {e}") from e
    return LoadedModel(pipe=pipe, features=list(config["features"]), seuil=float(config["seuil"]),
                       score_kind=config["score"], k_alarme=int(config["alarme_k_lignes"]), version=str(mv.version),
                       alias=alias, algorithme=str(config.get("algorithme", "?")), tags=dict(mv.tags))
