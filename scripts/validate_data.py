#!/usr/bin/env python3
"""Valide un jeu de données avant l'entraînement (voir src/validation/data_checks.py et docs/pipeline-ml.md).

Code de sortie 0 si tous les contrôles réussissent, 1 sinon (le pipeline s'arrête alors).

Exemples :
    python scripts/validate_data.py                              # dataset_v2
    python scripts/validate_data.py --json-out validation.json   # garde aussi le résultat en JSON
    python scripts/validate_data.py --write-profile              # crée le profil de NaN (une seule fois, jamais écrasé)
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.validation.data_checks import (build_profile, load_profile, run_checks, sha256_16,  # noqa: E402
                                        summary)

DATA = ROOT / "data" / "processed" / "dataset_v2.parquet"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--manifest", type=Path, default=None, help="défaut : <données>.manifest.json")
    ap.add_argument("--profile", type=Path, default=None, help="défaut : src/validation/profiles/<jeu>.profile.json")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--write-profile", action="store_true", help="crée le profil (refuse d'en écraser un)")
    args = ap.parse_args(argv)

    data = args.data
    manifest_path = args.manifest or data.with_suffix(".manifest.json")
    profile_path = args.profile or ROOT / "src" / "validation" / "profiles" / f"{data.stem}.profile.json"
    if not data.exists() or not manifest_path.exists():
        sys.exit(f"Données ou manifeste absents ({data}, {manifest_path}) : lancer `dvc pull` sur ces deux fichiers.")
    df = pd.read_parquet(data)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sha = sha256_16(data)

    if args.write_profile:
        if profile_path.exists():
            sys.exit(f"{profile_path} existe déjà : un profil n'est jamais écrasé.")
        profile_path.write_text(json.dumps(build_profile(df, manifest, sha), indent=2, ensure_ascii=False) + "\n",
                                encoding="utf-8")
        print(f"Profil écrit : {profile_path} (jeu {manifest['name']}, empreinte {sha})")
        return 0
    if not profile_path.exists():
        sys.exit(f"Profil absent : {profile_path} (le créer une seule fois avec --write-profile).")

    checks = run_checks(df, manifest, load_profile(profile_path), sha)
    for c in checks:
        print(f"  {'OK    ' if c.ok else 'ÉCHEC '} {c.name}" + ("" if c.ok else f"  -> {c.detail}"))
    result = {**summary(checks), "dataset": manifest["name"], "sha256_16": sha, "lignes": int(len(df))}
    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    failed = [c.name for c in checks if not c.ok]
    print(f"\n{len(checks) - len(failed)} contrôles réussis sur {len(checks)}.")
    if failed:
        print("VALIDATION ÉCHOUÉE : " + " | ".join(failed))
        return 1
    print("Validation réussie.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
