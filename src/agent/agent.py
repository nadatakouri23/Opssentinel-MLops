"""L'agent : faits -> LLM -> vérification -> diagnostic (ou « inconnu » si la réponse est douteuse), le tout tracé."""
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.agent.facts import build_facts, render_user_message
from src.agent.llm import LLMError
from src.agent.prompt import DEFAULT_VERSION, load_prompt
from src.agent.tracing import Tracer
from src.agent.validate import unknown_diagnostic, validate


@dataclass
class Diagnosis:
    diagnostic: dict
    ok: bool                                    # la réponse du LLM a passé la vérification
    problemes: list = field(default_factory=list)
    inventees: list = field(default_factory=list)
    avertissements: list = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    raw: str = ""
    llm_error: Optional[str] = None
    trace: dict = field(default_factory=dict)


class DiagnosticAgent:
    def __init__(self, llm, prompt_version: str = DEFAULT_VERSION, tracer: Optional[Tracer] = None):
        self.llm = llm
        self.prompt = load_prompt(prompt_version)
        self.tracer = tracer or Tracer(trace_file=None)

    def diagnose(self, event: dict, window: pd.DataFrame, tags: Optional[dict] = None) -> Diagnosis:
        facts = build_facts(event, window)
        user = render_user_message(event, facts)
        token = self.tracer.start("diagnostic_alarme", {"systeme": self.prompt.text, "message": user, "faits": facts})
        attrs = {"prompt_version": self.prompt.version, "prompt_sha256": self.prompt.sha256,
                 "fournisseur": getattr(self.llm, "provider", "?"), "modele": getattr(self.llm, "model", "?"),
                 **(tags or {})}
        resp, error = None, None
        try:
            resp = self.llm.complete(self.prompt.text, user)
        except LLMError as e:
            error = str(e)
        if resp is not None:
            attrs.update(tokens_entree=resp.input_tokens, tokens_sortie=resp.output_tokens,
                         cout_estime_usd=round(resp.cost_usd, 6), duree_llm_s=round(resp.duration_s, 3))
            verdict = validate(resp.text, facts)
            d = Diagnosis(verdict["diagnostic"], verdict["ok"], verdict["problemes"], verdict["inventees"],
                          verdict["avertissements"], facts, resp.text)
        else:
            d = Diagnosis(unknown_diagnostic([f"LLM indisponible : {error}"]), False, [f"LLM indisponible : {error}"],
                          [], [], facts, "", error)
        attrs.update(reponse_valide=d.ok, valeurs_inventees=len(d.inventees))
        d.trace = self.tracer.finish(token, {"reponse_brute": d.raw, "diagnostic": d.diagnostic}, attrs, error)
        return d
