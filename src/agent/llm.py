"""Les LLM derrière une seule interface : complete(system, user) -> LLMResponse.

  - AnthropicLLM : API Claude (clé dans l'environnement, jamais dans le code) ;
  - GeminiLLM    : API Gemini de Google (clé GEMINI_API_KEY dans l'environnement, jamais dans le code) ;
  - OllamaLLM    : modèle local via Ollama (http://localhost:11434), sans clé ni Internet ;
  - FakeLLM      : réponses imposées, pour les tests (aucun réseau) ;
  - RulesLLM     : « LLM » sans LLM : des règles fixes sur les mêmes faits (point de comparaison et secours hors ligne).
Aucune clé n'est lue ici ni écrite dans une trace.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
# Prix en dollars par million de tokens (entrée, sortie), tarifs publics de l'API ; ESTIMATION, la facture fait foi.
PRICES = {"gemini-2.5-flash": (0.30, 2.50), "claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}


class LLMError(RuntimeError):
    """Appel impossible (clé absente, réseau, refus du modèle...)."""


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    duration_s: float = 0.0
    cost_usd: float = 0.0


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000


def load_env_file(path: Optional[Path] = None) -> list:
    """Lit un fichier .env (KEY=valeur) dans os.environ SANS écraser l'existant. Retourne les NOMS lus, jamais les valeurs."""
    path = path or ROOT / ".env"
    names = []
    if not path.is_file():
        return names
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            names.append(k)
    return names


class AnthropicLLM:
    provider = "anthropic"

    def __init__(self, model: str = DEFAULT_ANTHROPIC_MODEL, max_tokens: int = 1024, client=None):
        self.model, self.max_tokens = model, max_tokens
        self._client = client

    def _get_client(self):
        if self._client is None:
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise LLMError("ANTHROPIC_API_KEY absente : renseigne-la dans le fichier .env (voir docs/agent.md), pas ici.")
            try:
                import anthropic
            except ImportError as e:
                raise LLMError("paquet 'anthropic' absent : pip install -r requirements-agent.txt") from e
            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, system: str, user: str) -> LLMResponse:
        client = self._get_client()
        t0 = time.perf_counter()
        try:
            r = client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                       output_config={"effort": "low"},
                                       messages=[{"role": "user", "content": user}])
        except Exception as e:      # erreurs typées du SDK : message sans la clé
            raise LLMError(f"appel Claude impossible : {type(e).__name__}") from e
        dt = time.perf_counter() - t0
        if getattr(r, "stop_reason", None) == "refusal":
            raise LLMError("le modèle a refusé de répondre (stop_reason=refusal)")
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        i, o = int(r.usage.input_tokens), int(r.usage.output_tokens)
        return LLMResponse(text, self.model, self.provider, i, o, dt, estimate_cost(self.model, i, o))


class GeminiLLM:
    """API Gemini (Google AI Studio) en HTTP direct. Clé GEMINI_API_KEY dans l'environnement, envoyée en en-tête (jamais dans l'URL)."""
    provider = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str = DEFAULT_GEMINI_MODEL, timeout: float = 60.0, opener=None):
        self.model, self.timeout = model, timeout
        self._open = opener or urllib.request.urlopen

    def complete(self, system: str, user: str) -> LLMResponse:
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY absente : renseigne-la dans le fichier .env (voir docs/agent.md), pas ici.")
        body = json.dumps({"systemInstruction": {"parts": [{"text": system}]},
                           "contents": [{"role": "user", "parts": [{"text": user}]}],
                           "generationConfig": {"responseMimeType": "application/json", "temperature": 0,
                                                "maxOutputTokens": 4096}}).encode("utf-8")
        req = urllib.request.Request(self.URL.format(model=self.model), data=body,
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        t0 = time.perf_counter()
        try:
            with self._open(req, timeout=self.timeout) as resp:
                d = json.load(resp)
        except urllib.error.HTTPError as e:
            raise LLMError(f"appel Gemini refusé (HTTP {e.code}) : clé invalide, quota atteint ou modèle inconnu ?") from e
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            raise LLMError(f"appel Gemini impossible ({type(e).__name__})") from e
        dt = time.perf_counter() - t0
        cands = d.get("candidates") or []
        if not cands:
            raise LLMError(f"Gemini n'a rien répondu (blocage : {d.get('promptFeedback', {}).get('blockReason', 'inconnu')})")
        text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []))
        u = d.get("usageMetadata", {})
        i = int(u.get("promptTokenCount", 0))
        o = int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0))
        return LLMResponse(text, self.model, self.provider, i, o, dt, estimate_cost(self.model, i, o))


class OllamaLLM:
    provider = "ollama"

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, url: str = "http://localhost:11434", timeout: float = 120.0):
        self.model, self.url, self.timeout = model, url.rstrip("/"), timeout

    def complete(self, system: str, user: str) -> LLMResponse:
        body = json.dumps({"model": self.model, "stream": False, "format": "json", "options": {"temperature": 0},
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(self.url + "/api/chat", data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                d = json.load(resp)
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            raise LLMError(f"Ollama injoignable ou en erreur ({type(e).__name__}) : est-il lancé, le modèle est-il téléchargé ?") from e
        dt = time.perf_counter() - t0
        return LLMResponse(d.get("message", {}).get("content", ""), self.model, self.provider,
                           int(d.get("prompt_eval_count", 0)), int(d.get("eval_count", 0)), dt, 0.0)


class FakeLLM:
    """Faux LLM pour les tests : renvoie le texte donné (ou celui d'une fonction du message), compte les appels."""
    provider = "fake"

    def __init__(self, reply, model: str = "fake-1"):
        self.reply, self.model, self.calls = reply, model, []

    def complete(self, system: str, user: str) -> LLMResponse:
        self.calls.append((system, user))
        text = self.reply(system, user) if callable(self.reply) else self.reply
        if isinstance(text, Exception):
            raise text
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        return LLMResponse(text, self.model, self.provider, len(user) // 4, len(text) // 4, 0.0, 0.0)


# ------------------------------------------------------------------------------------------ règles sans LLM
_FACT = re.compile(r"^- (\S+) \| .*? \| valeur = (\S+)$", re.M)


def _facts_from_user(user: str) -> dict:
    out = {}
    for fid, v in _FACT.findall(user):
        out[fid] = None if v == "null" else float(v)
    return out


def rules_diagnosis(facts: dict) -> dict:
    """Règles fixes, écrites d'après les incidents d'ENTRAÎNEMENT (jamais val/test) : sert de plancher de comparaison."""
    from src.agent.validate import SERVICES
    pairs = {}                                  # (colonne) -> (avant, maintenant)
    for fid, v in facts.items():
        m = re.fullmatch(r"mesure\.(.+)\.(maintenant|il_y_a_60s)", fid)
        if m:
            pairs.setdefault(m.group(1), {})[m.group(2)] = v
    def ev(col):
        return [{"id": f"mesure.{col}.maintenant", "valeur": facts[f"mesure.{col}.maintenant"]},
                {"id": f"mesure.{col}.il_y_a_60s", "valeur": facts[f"mesure.{col}.il_y_a_60s"]}]
    # 1) mesures d'un conteneur disparues -> stop
    for s in SERVICES:
        for kind in ("cpu", "mem"):
            c = pairs.get(f"{kind}_{s}")
            if c and c.get("maintenant") is None and c.get("il_y_a_60s") is not None:
                return _rule_out(s, "stop", "haute", ev(f"{kind}_{s}"),
                                 f"La mesure {kind}_{s} n'existe plus alors qu'elle existait avant. "
                                 f"Le conteneur du service {s} semble arrêté. Le type probable est donc stop.")
    # 2) latences en hausse sur plusieurs pages -> spike
    lat = [(c, p) for c, p in pairs.items() if c.startswith("lat95_") and p.get("maintenant") and p.get("il_y_a_60s")
           and p["maintenant"] > 2 * p["il_y_a_60s"]]
    if len(lat) >= 3:
        c, _ = lat[0]
        return _rule_out("inconnu", "spike", "moyenne", ev(c),
                         f"Plusieurs latences du site ont fortement augmenté, par exemple {c}. "
                         f"Aucun service précis ne ressort. Le type probable est un pic de charge (spike).")
    # 3) CPU d'un service qui explose -> cpu
    for s in SERVICES:
        c = pairs.get(f"cpu_{s}")
        if c and c.get("maintenant") and c.get("il_y_a_60s") and c["maintenant"] > 3 * c["il_y_a_60s"]:
            return _rule_out(s, "cpu", "moyenne", ev(f"cpu_{s}"),
                             f"Le CPU du service {s} a fortement augmenté (cpu_{s}). "
                             f"Les autres signaux ne contredisent pas cette hausse. Le type probable est cpu.")
    # 4) trafic réseau d'un service qui s'effondre alors que ses mesures existent -> pause
    for s in SERVICES:
        c = pairs.get(f"net_in_{s}")
        if c and c.get("maintenant") is not None and c.get("il_y_a_60s") and c["maintenant"] < 0.2 * c["il_y_a_60s"] \
                and pairs.get(f"cpu_{s}", {}).get("maintenant") is not None:
            return _rule_out(s, "pause", "faible", ev(f"net_in_{s}"),
                             f"Le trafic entrant du service {s} s'est effondré (net_in_{s}). "
                             f"Ses mesures existent encore, donc il n'est pas arrêté. Le type probable est pause.")
    return {"service": "inconnu", "type": "inconnu", "confiance": "faible", "preuves": [],
            "explication": "Aucune règle ne correspond aux faits. Le diagnostic est donc inconnu. Aucune valeur n'est citée."}


def _rule_out(service, typ, conf, preuves, text):
    return {"service": service, "type": typ, "confiance": conf, "preuves": preuves, "explication": text}


class RulesLLM:
    provider = "rules"
    model = "regles-v1"

    def complete(self, system: str, user: str) -> LLMResponse:
        t0 = time.perf_counter()
        d = rules_diagnosis(_facts_from_user(user))
        return LLMResponse(json.dumps(d, ensure_ascii=False), self.model, self.provider, 0, 0, time.perf_counter() - t0, 0.0)


def make_llm(name: str, model: Optional[str] = None):
    if name == "anthropic":
        return AnthropicLLM(model or DEFAULT_ANTHROPIC_MODEL)
    if name == "gemini":
        return GeminiLLM(model or DEFAULT_GEMINI_MODEL)
    if name == "ollama":
        return OllamaLLM(model or DEFAULT_OLLAMA_MODEL)
    if name == "rules":
        return RulesLLM()
    raise ValueError(f"fournisseur inconnu : {name!r} (anthropic, gemini, ollama, rules)")
