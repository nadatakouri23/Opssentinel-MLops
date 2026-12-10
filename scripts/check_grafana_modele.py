#!/usr/bin/env python3
"""Vérifie dans Grafana (en cours d'exécution) le tableau de bord « OpsSentinel - Modèle » et ses règles d'alerte.

Sans option : contrôle en lecture seule
  - le tableau de bord est chargé (provisionné depuis le dépôt) ;
  - les 3 règles d'alerte sont chargées, avec leur état actuel.

Avec --test-alerte-api (accord préalable : arrête l'API environ 3 minutes) :
  - arrête le conteneur `opssentinel-api`, suit la règle « API indisponible » (Normal -> Pending -> Firing),
  - REDÉMARRE le conteneur (toujours, même en cas d'erreur ou de Ctrl+C), suit le retour à Normal.
  Aucun volume n'est touché ; seul `docker stop` / `docker start` du conteneur est utilisé.

Le mot de passe Grafana n'est jamais affiché ni écrit : variables d'environnement GRAFANA_USER / GRAFANA_PASSWORD,
ou saisie masquée au lancement.

    python scripts/check_grafana_modele.py
    python scripts/check_grafana_modele.py --test-alerte-api
"""
import argparse
import base64
import getpass
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

DASHBOARD_UID = "opssentinel-modele"
EXPECTED_RULES = {"API indisponible", "Alarme active", "Trop de trous de mesure"}
CONTAINER = "opssentinel-api"


def make_getter(base, user, password):
    auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()

    def get(path):
        req = urllib.request.Request(base.rstrip("/") + path, headers={"Authorization": auth})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)
    return get


def rule_states(get):
    groups = get("/api/prometheus/grafana/api/v1/rules")["data"]["groups"]
    return {r["name"]: r for g in groups for r in g["rules"]}


def show(states, prefix=""):
    for name in sorted(states):
        r = states[name]
        print(f"{prefix}  {name:28s} état={r.get('state', '?'):9s} santé={r.get('health', '?')}")


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def follow(get, rule, target, timeout_s, label):
    """Suit une règle jusqu'à ce qu'elle atteigne `target` (inactive / pending / firing) ; imprime chaque changement."""
    last, t0 = None, time.time()
    while time.time() - t0 < timeout_s:
        state = rule_states(get).get(rule, {}).get("state", "absente")
        if state != last:
            print(f"   +{int(time.time() - t0):3d} s  {rule} : {state}", flush=True)
            last = state
        if state == target:
            return True
        time.sleep(10)
    print(f"   délai dépassé ({label}) : la règle n'a pas atteint « {target} »")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:3001")
    ap.add_argument("--test-alerte-api", action="store_true", help="arrête l'API ~3 min pour vérifier la règle « API indisponible »")
    args = ap.parse_args()

    user = os.environ.get("GRAFANA_USER") or (input("Utilisateur Grafana [admin] : ").strip() or "admin" if sys.stdin.isatty() else "admin")
    password = os.environ.get("GRAFANA_PASSWORD") or (getpass.getpass("Mot de passe Grafana (saisie masquée) : ") if sys.stdin.isatty() else "")
    if not password:
        sys.exit("Pas de mot de passe : définir GRAFANA_PASSWORD ou lancer ce script dans un terminal interactif.")
    get = make_getter(args.url, user, password)
    problems = []

    try:
        d = get(f"/api/dashboards/uid/{DASHBOARD_UID}")
        panels = [p for p in d["dashboard"]["panels"] if p["type"] != "row"]
        print(f"OK  tableau de bord chargé : « {d['dashboard']['title']} », {len(panels)} panneaux, dossier « {d['meta'].get('folderTitle')} », "
              f"provisionné depuis le dépôt : {d['meta'].get('provisioned')}")
    except urllib.error.HTTPError as e:
        problems.append(f"tableau de bord introuvable ou accès refusé (HTTP {e.code})")
        print("ÉCHEC tableau de bord :", problems[-1])
    try:
        states = rule_states(get)
        missing = EXPECTED_RULES - set(states)
        print(f"{'OK ' if not missing else 'ÉCHEC'} règles d'alerte chargées : {sorted(states)}")
        if missing:
            problems.append(f"règles absentes : {sorted(missing)} (redémarrer le conteneur grafana-opssentinel ?)")
        show(states)
    except urllib.error.HTTPError as e:
        problems.append(f"règles illisibles (HTTP {e.code})")
        states = {}
    if problems:
        sys.exit("ÉCHEC :\n  " + "\n  ".join(problems))

    if args.test_alerte_api:
        rule = "API indisponible"
        print(f"\nTest de la règle « {rule} » : arrêt du conteneur {CONTAINER}")
        running = docker("inspect", "-f", "{{.State.Running}}", CONTAINER).stdout.strip() == "true"
        if not running:
            sys.exit(f"{CONTAINER} ne tourne pas : rien à tester.")
        ok_fire = ok_back = False
        try:
            docker("stop", CONTAINER)
            ok_fire = follow(get, rule, "firing", 300, "déclenchement")
        finally:
            print(f"Redémarrage du conteneur {CONTAINER} ...")
            r = docker("start", CONTAINER)
            if r.returncode:
                print("ATTENTION : redémarrage impossible, à faire à la main : docker start " + CONTAINER, r.stderr.strip())
        ok_back = follow(get, rule, "inactive", 300, "retour à la normale")
        print("\nRésultat :", "déclenchement OK" if ok_fire else "PAS de déclenchement", "|", "retour à Normal OK" if ok_back else "PAS de retour à Normal")
        sys.exit(0 if ok_fire and ok_back else 1)


if __name__ == "__main__":
    main()
