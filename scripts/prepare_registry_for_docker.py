#!/usr/bin/env python3
"""Prépare une COPIE du registre MLflow utilisable dans un conteneur Linux (dossier deploy/registry/).

Pourquoi : le registre `mlruns/mlflow.db` note l'emplacement des modèles avec des chemins Windows absolus
(file:C:/Dev/Opssentinel-MLops/mlruns/...). Dans un conteneur Linux, ces chemins n'existent pas.

Ce que fait le script
  1. lit `mlruns/` en LECTURE SEULE (jamais modifié) ;
  2. copie la base (API de sauvegarde de SQLite) dans deploy/registry/mlflow.db et y remplace le préfixe Windows
     par `file:/mlruns` (le dossier de montage dans le conteneur) ;
  3. copie seulement les fichiers des modèles enregistrés (pas les autres exécutions) ;
  4. contrôle : plus aucun chemin Windows dans les emplacements d'artefacts, et chaque modèle enregistré a bien
     son fichier MLmodel dans la copie.

À lancer avant `docker compose up` (deploy/ est ignoré par Git, donc à refaire après chaque nouvel enregistrement
de modèle). Le dossier généré est monté en lecture seule sur /mlruns dans le conteneur.

    python scripts/prepare_registry_for_docker.py
    python scripts/prepare_registry_for_docker.py --refresh      # remplace une copie existante
"""
import argparse
import re
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "mlruns"
TARGET = ROOT / "deploy" / "registry"
CONTAINER_PREFIX = "file:/mlruns"
REGISTERED_NAME = "opssentinel-anomaly-detector"


def log(msg=""):
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="remplace deploy/registry/ s'il existe déjà (dossier généré)")
    args = ap.parse_args()

    db = SOURCE / "mlflow.db"
    if not db.exists():
        sys.exit(f"Registre introuvable : {db}. Lancer d'abord scripts/register_models.py.")
    if TARGET.exists() and any(TARGET.iterdir()):
        if not args.refresh:
            sys.exit(f"{TARGET.relative_to(ROOT)} existe déjà. Relancer avec --refresh pour le régénérer.")
        if TARGET.resolve().parent.name != "deploy":      # garde-fou : ne jamais supprimer ailleurs que dans deploy/
            sys.exit("Chemin de sortie inattendu, abandon.")
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)

    # --- 1. copie de la base (la source est ouverte en lecture seule)
    src = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    prefixes = {re.sub(r"/\d+$", "", r[0]) for r in src.execute("select artifact_location from experiments")
                if re.match(r"^file:.*/mlruns/\d+$", r[0])}
    if len(prefixes) != 1:
        sys.exit(f"Préfixe d'artefacts non unique ou introuvable dans le registre : {sorted(prefixes)}")
    old = prefixes.pop()
    dst = sqlite3.connect(TARGET / "mlflow.db")
    src.backup(dst)
    src.close()
    log(f"Préfixe du registre : {old}   ->   {CONTAINER_PREFIX}")

    # --- 2. réécriture du préfixe dans toutes les colonnes texte de la COPIE
    changed = 0
    for (table,) in dst.execute("select name from sqlite_master where type='table'").fetchall():
        for _, col, ctype, *_ in dst.execute(f'pragma table_info("{table}")').fetchall():
            if "CHAR" in ctype.upper() or "TEXT" in ctype.upper() or "CLOB" in ctype.upper():
                cur = dst.execute(f'update "{table}" set "{col}" = replace("{col}", ?, ?) where "{col}" like ?',
                                  (old, CONTAINER_PREFIX, f"%{old}%"))
                if cur.rowcount:
                    log(f"   {table}.{col} : {cur.rowcount} valeur(s) réécrite(s)")
                    changed += cur.rowcount
    dst.commit()

    # --- 3. copie des fichiers des modèles enregistrés
    versions = dst.execute("select version, source from model_versions where name = ?", (REGISTERED_NAME,)).fetchall()
    if not versions:
        sys.exit(f"Aucune version de « {REGISTERED_NAME} » dans le registre.")
    copied = []
    for version, source in versions:
        model_id = source.removeprefix("models:/")
        row = dst.execute("select artifact_location from logged_models where model_id = ?", (model_id,)).fetchone()
        if not row or not row[0].startswith(CONTAINER_PREFIX):
            sys.exit(f"Version {version} : emplacement du modèle {model_id} introuvable ou non réécrit ({row}).")
        rel = Path(row[0].removeprefix(CONTAINER_PREFIX + "/")).parent          # ex. 2/models/m-xxxx
        shutil.copytree(SOURCE / rel, TARGET / rel)
        copied.append((version, rel))
    dst.close()

    # --- 4. contrôles
    check = sqlite3.connect(f"file:{(TARGET / 'mlflow.db').as_posix()}?mode=ro", uri=True)
    pattern = re.compile(r"(?<![A-Za-z])[A-Za-z]:[/\\]")        # lettre de lecteur isolée (pas le « e: » de file:)
    bad = []
    for table, col in (("experiments", "artifact_location"), ("runs", "artifact_uri"),
                       ("logged_models", "artifact_location"), ("model_versions", "source")):
        bad += [(table, v[0]) for v in check.execute(f'select "{col}" from "{table}"') if v[0] and pattern.search(v[0])]
    check.close()
    if bad:
        sys.exit(f"Chemins Windows restants dans la copie : {bad[:3]} ...")
    for version, rel in copied:
        if not (TARGET / rel / "artifacts" / "MLmodel").exists():
            sys.exit(f"Version {version} : fichier MLmodel absent de la copie ({rel}).")
        log(f"   version {version} : {rel.as_posix()} ({sum(f.stat().st_size for f in (TARGET / rel).rglob('*') if f.is_file()) / 1e6:.2f} Mo)")
    size = sum(f.stat().st_size for f in TARGET.rglob("*") if f.is_file()) / 1e6
    log(f"\nOK : {changed} valeur(s) réécrite(s), aucun chemin Windows restant, {len(copied)} modèle(s) copié(s), {size:.1f} Mo.")
    log(f"Copie prête : {TARGET.relative_to(ROOT)}   (montée en lecture seule sur /mlruns dans le conteneur)")


if __name__ == "__main__":
    main()
