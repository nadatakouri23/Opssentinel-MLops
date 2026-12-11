#!/usr/bin/env python3
"""Lance le pipeline ML sur GitHub (`gh workflow run`), après confirmation. Rien n'est lancé automatiquement.

Ce script n'a besoin d'aucun jeton : il utilise la connexion de la commande `gh` (faite une fois avec `gh auth login`).
Il affiche d'abord la dernière recommandation du service de dérive (reports/drift/derniere_recommandation.json)
puis demande « oui » avant de lancer. Le pipeline ne tourne que depuis la branche main.

Exemples :
    python scripts/lancer_pipeline_ml.py
    python scripts/lancer_pipeline_ml.py --raison "derive detectee" --oui     # sans question (à éviter en usage normal)
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECOMMENDATION = ROOT / "reports" / "drift" / "derniere_recommandation.json"
WORKFLOW = "pipeline-ml.yml"
REF = "main"


def read_recommendation(path=None):
    path = path or RECOMMENDATION
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def build_command(raison, gh="gh", essai=False):
    cmd = [gh, "workflow", "run", WORKFLOW, "--ref", REF, "-f", f"raison={raison}"]
    return cmd + (["-f", "essai_promotion=true"] if essai else [])


def main(argv=None, ask=input, run=subprocess.run, which=shutil.which):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raison", default=None, help="noté dans MLflow (défaut : la raison de la recommandation, sinon « manuel »)")
    ap.add_argument("--oui", action="store_true", help="ne pas demander de confirmation")
    ap.add_argument("--essai-promotion", action="store_true",
                    help="répète la promotion sur un modèle JETABLE (le vrai registre n'est pas touché ; l'approbation GitHub reste demandée)")
    args = ap.parse_args(argv)

    gh = which("gh")
    if not gh:
        print("La commande `gh` est introuvable (ouvrir un nouveau terminal après son installation).")
        return 2
    reco = read_recommendation()
    if reco:
        print("Dernière recommandation du service de dérive :")
        print("  " + json.dumps(reco, ensure_ascii=False))
    else:
        print("Aucune recommandation de dérive trouvée (reports/drift/derniere_recommandation.json).")
    raison = args.raison or ("derive detectee" if reco and reco.get("derive_detectee") else "manuel")
    cmd = build_command(raison, gh, args.essai_promotion)
    print(f"\nCommande : {' '.join(cmd)}")
    print("Le pipeline valide les données, entraîne un challenger et rend un verdict.")
    print("Une promotion n'a lieu que si le verdict est « éligible » ET après VOTRE approbation dans GitHub "
          "(environnement « production »)." + (" Mode essai : modèle jetable, le vrai registre n'est pas touché." if args.essai_promotion else ""))
    if not args.oui and ask("Lancer le pipeline ML sur GitHub ? Tapez « oui » pour confirmer : ").strip().lower() != "oui":
        print("Annulé : rien n'a été lancé.")
        return 1
    done = run(cmd, text=True)
    return done.returncode


if __name__ == "__main__":
    sys.exit(main())
