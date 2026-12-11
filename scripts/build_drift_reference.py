#!/usr/bin/env python3
"""Construit la RÉFÉRENCE de la détection de dérive : les lignes normales du train de dataset_v2.

Les features sont celles du modèle champion (liste lue dans le registre), calculées avec le code de l'entraînement
(`src/features`). Seules les lignes `split == train` ET `y_anomaly == 0` entrent dans la référence : jamais val, test,
`test_externe` ni une session de démonstration. Le script refuse tout autre jeu de données que dataset_v2.

  python scripts/build_drift_reference.py                       # registre local (mlruns/), aucun secret
  python scripts/build_drift_reference.py --tracking-uri <uri>  # autre registre (identifiants dans MLFLOW_TRACKING_USERNAME/PASSWORD)

Sortie (dossier ignoré par Git) : reports/drift/reference/reference.parquet + reference.meta.json
Détails : docs/derive.md
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.features.baseline_features import build_features  # noqa: E402
from src.serving.model import load_from_registry  # noqa: E402

ALLOWED_DATASET = "dataset_v2.parquet"
OUT_DIR = Path("reports/drift/reference")


def build_reference(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Lignes normales du train, avec assez d'historique dans leur segment, colonnes = `features`."""
    df = df.sort_values("epoch").reset_index(drop=True)
    X, eligible = build_features(df)
    missing = [f for f in features if f not in X.columns]
    if missing:
        raise SystemExit(f"Le modèle utilise des features que le calcul ne produit pas : {missing[:5]}")
    keep = (df["split"] == "train").to_numpy() & (df["y_anomaly"] == 0).to_numpy() & eligible
    return X.loc[keep, features].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=f"data/processed/{ALLOWED_DATASET}")
    ap.add_argument("--tracking-uri", default=os.environ.get("OPSSENTINEL_TRACKING_URI", "sqlite:///mlruns/mlflow.db"))
    ap.add_argument("--model-name", default="opssentinel-anomaly-detector")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--out", default=str(OUT_DIR))
    args = ap.parse_args()
    os.chdir(ROOT)

    path = Path(args.dataset)
    if path.name != ALLOWED_DATASET:
        sys.exit(f"Seul {ALLOWED_DATASET} est accepté (aucun autre jeu de données) : reçu {path.name}.")
    model = load_from_registry(args.tracking_uri, args.model_name, args.alias)
    df = pd.read_parquet(path)
    ref = build_reference(df, model.features)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref.to_parquet(out / "reference.parquet", index=False)
    meta = {"dataset": path.name, "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "filtre": "split == train et y_anomaly == 0", "lignes": int(len(ref)), "n_features": len(model.features),
            "features": model.features, "modele": {"version": model.version, "alias": model.alias, "algorithme": model.algorithme},
            "cree_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "reference.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Référence : {len(ref)} lignes normales du train, {len(model.features)} features "
          f"(modèle v{model.version} {model.alias}) -> {out}")


if __name__ == "__main__":
    main()
