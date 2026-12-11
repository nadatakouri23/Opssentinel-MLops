"""Chargement du modèle depuis le registre MLflow et calcul du score (sans aucun réglage).

La liste des features, le seuil, le type de score et la règle d'alarme viennent des métadonnées enregistrées avec
le modèle (`config.json`) : l'API ne les connaît pas « en dur », elle ne peut donc pas diverger de l'entraînement.
"""
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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

    def expliquer(self, ligne: pd.Series, n: int = 5) -> dict:
        """Les `n` features qui contribuent le plus au score de `ligne`, SEULEMENT si le calcul est exact.

        Pour une normalisation (StandardScaler) suivie d'une régression logistique, le score est la somme
        `ordonnée à l'origine + Σ coefficient × valeur normalisée` : chaque terme est la contribution de sa feature
        (positive = pousse vers l'alarme). Pour tout autre modèle (forêt aléatoire, etc.), aucune contribution par
        feature n'existe à un instant donné : on le dit, on n'invente rien (pas d'importance globale à la place).
        """
        steps = [step for _, step in getattr(self.pipe, "steps", [])]
        last = steps[-1] if steps else self.pipe
        linear = (len(steps) == 2 and isinstance(steps[0], StandardScaler) and isinstance(steps[1], LogisticRegression)
                  and self.score_kind == "decision_function" and steps[1].coef_.shape == (1, len(self.features)))
        if not linear:
            return {"disponible": False, "contributions": None,
                    "explication": f"contributions non disponibles : {type(last).__name__} n'est pas une régression "
                                   f"logistique avec normalisation (modèle non linéaire) ; aucune explication inventée."}
        scaler, lr = steps
        z = scaler.transform(pd.DataFrame([ligne[self.features].to_numpy(dtype=float)], columns=self.features))[0]
        coef = lr.coef_[0]
        contrib = coef * z
        order = np.argsort(-contrib, kind="stable")[:n]
        return {"disponible": True,
                "contributions": [{"feature": self.features[i], "contribution": float(contrib[i]),
                                   "valeur_normalisee": float(z[i]), "coefficient": float(coef[i])} for i in order],
                "explication": f"régression logistique : contribution = coefficient × valeur normalisée ; les {n} plus fortes, "
                               f"de la plus haute à la plus basse (une valeur négative réduit le score)."}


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
