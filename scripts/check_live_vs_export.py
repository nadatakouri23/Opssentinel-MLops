#!/usr/bin/env python3
"""Vérifie sur le VRAI Prometheus que le calcul en direct redonne exactement les lignes et les features de dataset_v2.

Pour un échantillon de lignes passées de dataset_v2 (au moins 12 lignes précédentes dans leur segment) :
  1. relit les 13 lignes correspondantes dans Prometheus avec le code « en direct » (mêmes requêtes que l'export) ;
  2. les compare aux valeurs de dataset_v2 : mêmes valeurs, mêmes cases vides (NaN) ;
  3. calcule les features en direct et les compare à celles de l'entraînement.

Prérequis : pile de monitoring démarrée AVEC ses données (Prometheus garde 15 jours : les mesures du
3 et 4 décembre 2026 disparaissent vers le 18 décembre). TeaStore et Locust n'ont pas besoin de tourner.
Lecture seule : rien n'est écrit, ni dans Prometheus ni dans data/.

    python scripts/check_live_vs_export.py            # 40 lignes tirées au hasard (graine fixe)
    python scripts/check_live_vs_export.py --n 200
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features.baseline_features import build_features  # noqa: E402
from src.features.live import RAW_COLUMNS, WINDOW_ROWS, fetch_raw_window, window_features  # noqa: E402

DATA = "data/processed/dataset_v2.parquet"
RETENTION_S = 15 * 86400


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:9090")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--tolerance", type=float, default=1e-9)
    args = ap.parse_args()

    try:
        urllib.request.urlopen(args.url.rstrip("/") + "/-/ready", timeout=5).read()
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Prometheus injoignable ({e}). Démarrer la pile de monitoring (Docker) puis relancer.")

    df = pd.read_parquet(DATA).sort_values("epoch").reset_index(drop=True)
    offline, _ = build_features(df)
    full = np.flatnonzero((df.groupby("segment_id").cumcount() >= WINDOW_ROWS - 1).to_numpy())
    recent = full[df["epoch"].to_numpy()[full - (WINDOW_ROWS - 1)] > time.time() - RETENTION_S + 3600]
    if len(recent) < len(full):
        print(f"Note : {len(full) - len(recent)} lignes sur {len(full)} sont hors rétention Prometheus (15 j) : écartées.")
    if not len(recent):
        sys.exit("Aucune ligne dans la période de rétention de Prometheus : la comparaison est impossible.")
    pos = np.sort(np.random.default_rng(args.seed).choice(recent, size=min(args.n, len(recent)), replace=False))

    raw_diff, nan_mismatch, feat_diff, unknown, bad = 0.0, 0, 0.0, set(), 0
    for i in pos:
        window, unk = fetch_raw_window(args.url, int(df.at[i, "epoch"]))
        unknown.update(unk)
        expected = df.iloc[i - WINDOW_ROWS + 1:i + 1][RAW_COLUMNS].reset_index(drop=True)
        got = window[RAW_COLUMNS]
        both = ~(expected.isna().to_numpy() | got.isna().to_numpy())
        mism = int((expected.isna().to_numpy() != got.isna().to_numpy()).sum())
        nan_mismatch += mism
        scale = np.maximum(np.abs(expected.to_numpy()), 1.0)
        d = float(np.max(np.where(both, np.abs(expected.to_numpy() - got.to_numpy()) / scale, 0.0)))
        raw_diff = max(raw_diff, d)
        if mism == 0 and d < args.tolerance:
            fd = float(np.max(np.abs(window_features(window).to_numpy() - offline.loc[i].to_numpy())))
            feat_diff = max(feat_diff, fd)
        else:
            bad += 1
    print(f"Lignes comparées : {len(pos)} (de {len(recent)} possibles), graine {args.seed}")
    print(f"Mesures brutes : écart relatif maximal {raw_diff:.3e} ; cases vides différentes : {nan_mismatch} ; "
          f"lignes en désaccord : {bad}")
    print(f"Features : écart maximal {feat_diff:.3e} (sur les lignes dont les mesures brutes concordent)")
    print(f"Séries Prometheus inconnues du dataset : {sorted(unknown) or 'aucune'}")
    ok = bad == 0 and feat_diff < args.tolerance
    print("RÉSULTAT :", "IDENTIQUE" if ok else "DIFFÉRENCES : à examiner avant tout usage en production")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
