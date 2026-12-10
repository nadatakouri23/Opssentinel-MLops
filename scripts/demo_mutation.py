"""Démonstration : les tests d'identité détectent vraiment une erreur dans le calcul en direct.

Un test qui ne peut jamais échouer ne prouve rien. Ce script casse volontairement le code, montre que les
tests échouent (avec l'écart mesuré), puis remet le code comme avant et montre que les tests repassent.

  python scripts/demo_mutation.py --mutation fenetre-55s

Mutation `fenetre-55s` : la fenêtre du calcul en direct passe de 13 lignes (60 s + ligne courante) à 12 lignes
(55 s). Le modèle recevrait alors des features calculées sur un historique trop court.

Sécurité : seul src/features/live.py est modifié, temporairement. Le fichier d'origine est copié dans le dossier
temporaire, puis remis en place dans tous les cas (erreur, Ctrl+C, arrêt du terminal) et vérifié par empreinte.
Si le script a été tué brutalement (coupure de courant), le lancement suivant restaure d'abord le fichier.
Durée : environ 1 min 20 (rejeu synthétique avec un jeu de données ; pas les tests lents).
"""
import argparse
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "src" / "features" / "live.py"
BACKUP = Path(tempfile.gettempdir()) / "opssentinel_live.py.demo_backup"
MARKER = "# MUTATION-DEMO"
# Tests rapides de rejeu : calcul en direct (fenêtres de 13 lignes) contre calcul d'entraînement.
TESTS = ["tests/test_live_features.py::test_rejeu_synthetique_autres_graines[1]"]
TIMEOUT_S = 60


def mutation_fenetre_55s(src: str) -> str:
    old = "WINDOW_ROWS = BASE_ROWS + 1"
    if src.count(old) != 1:
        sys.exit(f"Mutation impossible : la ligne `{old}` n'est pas présente une seule fois dans {LIVE.name}.")
    return src.replace(old, f"WINDOW_ROWS = BASE_ROWS  {MARKER} : 12 lignes = 55 s au lieu de 13 = 60 s")


MUTATIONS = {"fenetre-55s": mutation_fenetre_55s}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore():
    """Remet le fichier d'origine (copie binaire) et supprime la sauvegarde."""
    if BACKUP.exists():
        shutil.copyfile(BACKUP, LIVE)
        BACKUP.unlink()


def run_tests(label: str):
    """Code de retour de pytest (0 = tout passe), ou None si les tests n'ont pas fini à temps."""
    print(f"\n--- {label} ---", flush=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", *TESTS, "-q", "--tb=short", "-p", "no:cacheprovider"],
                           cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        print(f"Tests interrompus après {TIMEOUT_S} s.")
        return None
    for line in p.stdout.splitlines():
        if line.startswith(("FAILED", "ERROR")) or line.startswith("E   ") or " passed" in line or " failed" in line:
            print("  ", line[:180])
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mutation", choices=sorted(MUTATIONS), help="la mutation à appliquer (aucune par défaut : rien n'est fait)")
    args = ap.parse_args()

    if BACKUP.exists():   # une exécution précédente a été tuée sans pouvoir restaurer
        print("Sauvegarde laissée par une exécution interrompue : restauration de live.py.")
        restore()
    if not args.mutation:
        ap.print_help()
        return 0
    original = LIVE.read_text(encoding="utf-8")
    if MARKER in original:
        sys.exit(f"{LIVE.name} contient déjà une mutation ({MARKER}) : restaure-le avec `git checkout` ou depuis une copie.")
    before = digest(LIVE)

    # Ctrl+C est déjà géré par `finally` ; on traite aussi l'arrêt du terminal / `kill`.
    for sig in (signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            signal.signal(sig, lambda *_: sys.exit(130))

    shutil.copyfile(LIVE, BACKUP)
    mutated_code = failed_code = None
    try:
        print(f"Mutation « {args.mutation} » appliquée à {LIVE.relative_to(ROOT)} (temporairement).")
        LIVE.write_text(MUTATIONS[args.mutation](original), encoding="utf-8", newline="")
        failed_code = run_tests("1. AVEC la mutation : les tests doivent ÉCHOUER")
    finally:
        restore()
    after = digest(LIVE)
    print(f"\nCode restauré : empreinte {'IDENTIQUE' if after == before else 'DIFFÉRENTE (!)'} à celle d'avant.")
    if after != before:
        return 3
    ok_code = run_tests("2. APRÈS restauration : les tests doivent REPASSER")

    if failed_code is None or ok_code is None:
        print("\nRésultat : INCONCLUSIF (tests trop lents sur cette machine).")
        return 1
    detected, back = failed_code != 0, ok_code == 0
    print("\nRésultat :",
          "mutation détectée (tests en échec)" if detected else "MUTATION NON DÉTECTÉE (les tests sont trop faibles)",
          "; tests repassés après restauration." if back else "; tests toujours en échec après restauration (!).")
    return 0 if detected and back else 1


if __name__ == "__main__":
    sys.exit(main())
