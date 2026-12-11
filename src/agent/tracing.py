"""Traçage de chaque appel : entrée, réponse, durée, tokens, coût estimé, version du prompt.

Deux sorties, indépendantes :
  - un fichier local reports/agent/traces.jsonl (toujours, Git l'ignore) ;
  - une « trace » MLflow (span) vers le serveur de suivi (DagsHub) si MLFLOW_TRACKING_URI est défini et si on l'a demandé.
Le traçage ne fait JAMAIS échouer le diagnostic : une erreur de traçage est notée, pas levée.
"""
import json
import os
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_TRACE_FILE = ROOT / "reports" / "agent" / "traces.jsonl"
EXPERIMENT = "opssentinel-agent-llmops"
MAX_TEXT = 20000            # une entrée/réponse plus longue est coupée dans la trace (le prompt est de toute façon versionné)


def _clip(s: str) -> str:
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT] + "…[coupé]"


class Tracer:
    def __init__(self, trace_file: Optional[Path] = DEFAULT_TRACE_FILE, mlflow_enabled: bool = False,
                 tracking_uri: Optional[str] = None, experiment: str = EXPERIMENT):
        self.trace_file = Path(trace_file) if trace_file else None
        self.mlflow_enabled = False
        self.errors = []
        if mlflow_enabled:
            self._init_mlflow(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI"), experiment)

    def _init_mlflow(self, uri, experiment):
        if not uri:
            self.errors.append("MLflow demandé mais MLFLOW_TRACKING_URI absent : traces locales seulement")
            return
        try:
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")     # pas d'attente interminable si le serveur est lent
            os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
            import mlflow
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            self._mlflow = mlflow
            self.mlflow_enabled = True
        except Exception as e:
            self.errors.append(f"MLflow indisponible ({type(e).__name__}) : traces locales seulement")

    def start(self, name: str, inputs: dict):
        """Ouvre une trace ; retourne un jeton à passer à finish()."""
        token = {"t0": time.time(), "ns0": time.time_ns(), "inputs": inputs, "span": None, "name": name}
        if self.mlflow_enabled:
            try:
                token["span"] = self._mlflow.start_span_no_context(
                    name=name, span_type="CHAIN", inputs={k: (_clip(v) if isinstance(v, str) else v) for k, v in inputs.items()},
                    start_time_ns=token["ns0"])
            except Exception as e:
                self.errors.append(f"MLflow start : {type(e).__name__}")
        return token

    def finish(self, token: dict, outputs: dict, attributes: dict, error: Optional[str] = None) -> dict:
        """Ferme la trace et écrit la ligne locale. `attributes` : modèle, tokens, coût, version du prompt, durée..."""
        duration = time.time() - token["t0"]
        record = {"heure_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(token["t0"])), "nom": token["name"],
                  "duree_s": round(duration, 3), "entree": {k: (_clip(v) if isinstance(v, str) else v) for k, v in token["inputs"].items()},
                  "sortie": {k: (_clip(v) if isinstance(v, str) else v) for k, v in outputs.items()},
                  "attributs": attributes, "erreur": error}
        span = token.get("span")
        if span is not None:
            try:
                span.set_attributes({k: v for k, v in attributes.items() if v is not None})
                span.end(outputs=record["sortie"], status="ERROR" if error else "OK", end_time_ns=time.time_ns())
            except Exception as e:
                self.errors.append(f"MLflow end : {type(e).__name__}")
        if self.trace_file is not None:
            try:
                self.trace_file.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_file.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            except OSError as e:
                self.errors.append(f"écriture locale : {type(e).__name__}")
        return record

    def flush(self):
        """Attend l'envoi des traces MLflow (asynchrone) avant de quitter un script."""
        if self.mlflow_enabled:
            try:
                self._mlflow.flush_trace_async_logging()
            except Exception as e:
                self.errors.append(f"MLflow flush : {type(e).__name__}")
