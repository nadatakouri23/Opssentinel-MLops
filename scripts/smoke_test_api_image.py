#!/usr/bin/env python3
"""Test de démarrage de l'image Docker de l'API, SANS registre ni Prometheus (utilisé par le CI).

Vérifie qu'une image fraîchement construite :
  - démarre et répond sur /live (200) ;
  - signale honnêtement l'absence de modèle : /health = 503 avec le statut `modele_absent` ;
  - tourne avec un utilisateur sans privilèges (pas root) ;
  - expose la documentation (/docs) et les métriques (/metrics) ;
  - ne contient aucune variable d'environnement de type mot de passe / jeton / secret (l'image sera publique).
Le conteneur est toujours supprimé à la fin, même en cas d'échec. Aucun volume n'est créé ni monté.

    python scripts/smoke_test_api_image.py opssentinel-api:ci
"""
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

NAME = "opssentinel-api-smoke"


def docker(*args, check=True):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=check).stdout.strip()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


SECRET_NAME = re.compile(r"PASSWORD|TOKEN|SECRET|CREDENTIAL", re.IGNORECASE)


def secret_env_names(image):
    """Noms des variables d'environnement de l'image qui ressemblent à des secrets (valeurs jamais affichées)."""
    env = json.loads(docker("image", "inspect", "-f", "{{json .Config.Env}}", image)) or []
    return [e.split("=", 1)[0] for e in env if SECRET_NAME.search(e.split("=", 1)[0])]


def main(image):
    docker("rm", "-f", NAME, check=False)
    docker("run", "-d", "--name", NAME, "-p", "127.0.0.1:0:8000", image)
    problems = []
    try:
        leaked = secret_env_names(image)
        if leaked:
            problems.append(f"variables d'environnement suspectes dans l'image : {leaked}")
        else:
            print("OK  aucune variable de type mot de passe / jeton dans l'image")
        port = docker("port", NAME, "8000/tcp").splitlines()[0].rsplit(":", 1)[1]
        base = f"http://127.0.0.1:{port}"
        for _ in range(45):                                    # jusqu'à 90 s pour démarrer
            try:
                if get(base + "/live")[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(2)
        else:
            raise SystemExit("ÉCHEC : /live ne répond pas après 90 s")
        print("OK  /live répond 200")

        code, body = get(base + "/health")
        if code != 503 or json.loads(body).get("statut") != "modele_absent":
            problems.append(f"/health attendu 503 + modele_absent, reçu {code} {body[:120]}")
        else:
            print("OK  /health = 503 modele_absent (pas de registre monté : comportement attendu)")
        uid = docker("exec", NAME, "id", "-u")
        if uid == "0":
            problems.append("le conteneur tourne en root")
        else:
            print(f"OK  utilisateur non-root (uid {uid})")
        for path, needle in (("/docs", "swagger"), ("/metrics", "opssentinel_http_requests_total")):
            code, body = get(base + path)
            if code != 200 or needle not in body.lower():
                problems.append(f"{path} : attendu 200 contenant « {needle} », reçu {code}")
            else:
                print(f"OK  {path} répond 200")
    finally:
        if problems or sys.exc_info()[0]:
            print("--- journaux du conteneur ---")
            print(docker("logs", NAME, check=False))
        docker("rm", "-f", NAME, check=False)
    if problems:
        sys.exit("ÉCHEC :\n  " + "\n  ".join(problems))
    print("Test de démarrage de l'image : OK")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
