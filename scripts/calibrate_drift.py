#!/usr/bin/env python3
"""Reproduit le choix du seuil de distance par feature de la détection de dérive (voir docs/derive.md).

Compare les lignes NORMALES de val de dataset_v2 à la référence (lignes normales du train) pour plusieurs seuils de distance de
Wasserstein normalisée, et mesure la part de features « en dérive » : sur des données normales elle doit rester très en dessous
de 30 %. Ne lit ni le test, ni test_externe, ni une session de démonstration. À lancer dans l'environnement du service de dérive
(Evidently) :   python scripts/calibrate_drift.py
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from evidently import DataDefinition, Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402

from src.features.baseline_features import build_features  # noqa: E402
from src.monitoring.drift_data import FEATURE_DISTANCE, FEATURE_METHOD  # noqa: E402

REF = ROOT / "reports/drift/reference"


def count(ref, cur, feats, threshold):
    definition = DataDefinition(numerical_columns=feats)
    snap = Report([DataDriftPreset(method=FEATURE_METHOD, threshold=threshold)], include_tests=True).run(
        Dataset.from_pandas(cur, data_definition=definition), Dataset.from_pandas(ref, data_definition=definition))
    return sum(1 for t in snap.dict()["tests"] if t.get("id") == "drift" and str(t["status"]).endswith("FAIL"))


def main():
    feats = json.loads((REF / "reference.meta.json").read_text(encoding="utf-8"))["features"]
    ref = pd.read_parquet(REF / "reference.parquet")[feats]
    df = pd.read_parquet(ROOT / "data/processed/dataset_v2.parquet").sort_values("epoch").reset_index(drop=True)
    X, eligible = build_features(df)
    keep = (df["split"] == "val").to_numpy() & (df["y_anomaly"] == 0).to_numpy() & eligible          # val NORMAL seulement
    val = X.loc[keep, feats].reset_index(drop=True)
    print(f"référence : {len(ref)} lignes ; val normal : {len(val)} lignes ; {len(feats)} features ; seuil retenu : {FEATURE_DISTANCE}")
    print("seuil | val normal complet | 5 sous-échantillons de 240 lignes (pire cas)")
    for t in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
        full = count(ref, val, feats, t)
        sub = [count(ref, val.sample(240, random_state=k), feats, t) for k in range(5)]
        print(f"{t:5.2f} | {full:2d}/{len(feats)} ({full / len(feats):4.0%}) | {sub} pire {max(sub) / len(feats):.0%}"
              + ("   <- retenu" if t == FEATURE_DISTANCE else ""))


if __name__ == "__main__":
    main()
