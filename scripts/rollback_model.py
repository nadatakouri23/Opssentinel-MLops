#!/usr/bin/env python3
"""Retour arrière : remet l'alias « champion » sur la version qu'il remplaçait (étiquette « ancien_champion »).

À lancer à la main, après confirmation. Aucune version n'est supprimée ni modifiée (seule une étiquette « retire » est
ajoutée à la version retirée). L'API ne relit le registre qu'au démarrage : la redémarrer ensuite.

Le jeton n'est jamais écrit : MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD s'ils existent, sinon saisie masquée.

Exemples :
    python scripts/rollback_model.py --dry-run      # montre ce qui serait fait
    python scripts/rollback_model.py                # demande « oui » avant d'agir
"""
import argparse
import getpass
import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

URL = "https://dagshub.com/nadatakouri23/Opssentinel-MLops.mlflow"
NAME = "opssentinel-anomaly-detector"


def find_previous(client, name):
    """(version actuelle, version à restaurer) ; ValueError s'il n'y a rien à restaurer."""
    current = client.get_model_version_by_alias(name, "champion")
    candidates = [v for v in client.search_model_versions(f"name='{name}'")
                  if v.tags.get("ancien_champion") == "true" and v.tags.get("remplace_par_version") == str(current.version)]
    if not candidates:
        raise ValueError(f"aucune version étiquetée « ancien_champion » n'a été remplacée par la version {current.version}.")
    return current, max(candidates, key=lambda v: int(v.version))


def rollback(client, name, ask=input, dry_run=False, yes=False):
    current, previous = find_previous(client, name)
    print(f"Champion actuel : version {current.version} ({current.tags.get('algorithme', '?')}).")
    print(f"Retour arrière vers : version {previous.version} ({previous.tags.get('algorithme', '?')}).")
    if dry_run:
        print("[dry-run] rien n'a été modifié.")
        return None
    if not yes and ask("Remettre l'alias « champion » sur cette version ? Tapez « oui » pour confirmer : ").strip().lower() != "oui":
        print("Annulé : rien n'a été modifié.")
        return None
    client.set_registered_model_alias(name, "champion", str(previous.version))
    client.set_model_version_tag(name, str(current.version), "retire", "true")
    now = client.get_model_version_by_alias(name, "champion")
    if str(now.version) != str(previous.version):
        sys.exit("Contrôle raté : l'alias n'est pas sur la version attendue.")
    print(f"Fait : alias « champion » sur la version {now.version}. Redémarrer l'API : docker restart opssentinel-api")
    return str(now.version)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", URL))
    ap.add_argument("--name", default=NAME)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.tracking_uri.startswith("https://") and not os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        os.environ.setdefault("MLFLOW_TRACKING_USERNAME", input("Nom d'utilisateur DagsHub : ").strip())
        os.environ["MLFLOW_TRACKING_PASSWORD"] = getpass.getpass("Jeton DagsHub (saisie masquée) : ")
    import mlflow
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(args.tracking_uri)
    try:
        rollback(MlflowClient(), args.name, dry_run=args.dry_run)
    except ValueError as e:
        sys.exit(f"Rien à restaurer : {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
