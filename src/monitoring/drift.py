"""Calcul de la dérive avec Evidently (importé seulement au moment du calcul).

Evidently n'est pas encore compatible avec pandas 3 : ce module ne l'importe qu'à l'intérieur de `compute_drift`, qui tourne dans
l'image `docker/drift` (requirements-drift.txt, pandas 2.x). Tout le reste (données, seuil, service) s'importe sans Evidently.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from src.monitoring.drift_data import FEATURE_DISTANCE, FEATURE_METHOD, SHARE_THRESHOLD, min_drifted_features


@dataclass
class DriftResult:
    statut: str                                   # ok | donnees_insuffisantes | prometheus_indisponible | erreur_interne
    raison: str = ""
    n_features: int = 0
    n_drifted: Optional[int] = None
    share: Optional[float] = None
    drifted: list = field(default_factory=list)
    rows_current: Optional[int] = None
    rows_reference: Optional[int] = None

    @property
    def derive(self) -> bool:
        """Vrai si le nombre de features en dérive atteint le seuil (19 sur 63 à 30 %)."""
        return self.statut == "ok" and self.n_drifted is not None and self.n_drifted >= min_drifted_features(self.n_features)


def _drifted_columns(snapshot_dict: dict) -> list:
    """Colonnes dont le test de dérive d'Evidently a échoué (un test « drift » par colonne)."""
    out = []
    for t in snapshot_dict.get("tests", []):
        if t.get("id") == "drift" and str(t.get("status")).endswith("FAIL"):
            out.append(t["metric_config"]["params"]["column"])
    return out


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame, features: list, share_threshold: float = SHARE_THRESHOLD,
                  report_path: Optional[Path] = None) -> DriftResult:
    """Compare `current` à `reference` colonne par colonne avec Evidently ; écrit le rapport HTML si `report_path` est donné.

    Méthode : distance de Wasserstein normalisée, seuil `FEATURE_DISTANCE` (0,25) pour chaque feature (voir drift_data.py : le
    réglage par défaut d'Evidently signalerait de la dérive sur des données normales). On ne compte que les features du modèle.
    """
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=list(features))
    snapshot = Report([DataDriftPreset(method=FEATURE_METHOD, threshold=FEATURE_DISTANCE, drift_share=share_threshold)], include_tests=True).run(
        Dataset.from_pandas(current[features], data_definition=definition),
        Dataset.from_pandas(reference[features], data_definition=definition))
    drifted = _drifted_columns(snapshot.dict())
    if report_path is not None:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(report_path))
    return DriftResult(statut="ok", n_features=len(features), n_drifted=len(drifted), share=len(drifted) / len(features),
                       drifted=drifted, rows_current=len(current), rows_reference=len(reference))
