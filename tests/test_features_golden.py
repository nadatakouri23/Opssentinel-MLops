"""Les features ne dépendent pas de la version de pandas (pandas 3 dans l'API, pandas 2 dans le service de dérive).

Référence figée : calculée avec pandas 3.1 (tests/golden/features_make_frame.npz). Ce test tourne dans les DEUX environnements du CI.
Contrôle complémentaire fait à la main sur tout dataset_v2 (4 165 lignes x 85 features) : identiques bit à bit entre pandas 3.1.0 et 2.3.3.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.baseline_features import build_features

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_live_features import make_frame  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / "golden" / "features_make_frame.npz"


def test_features_identiques_quelle_que_soit_la_version_de_pandas():
    """Calculées avec pandas 3.1 puis figées ; recalculées ici (pandas 3 dans l'API, pandas 2 dans le service de dérive)."""
    gold = np.load(GOLDEN, allow_pickle=False)
    X, eligible = build_features(make_frame())
    assert list(X.columns) == list(gold["columns"])
    assert (eligible == gold["eligible"]).all()
    assert np.array_equal(X.to_numpy(), gold["values"]), f"pandas {pd.__version__} : features différentes de celles de l'entraînement"
