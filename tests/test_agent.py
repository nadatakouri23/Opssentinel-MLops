"""Agent de diagnostic (OPS-23) : tout avec un FAUX LLM, sans réseau, sans clé, sans Prometheus."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.agent import evalset
from src.agent.agent import DiagnosticAgent
from src.agent.facts import build_facts, render_user_message
from src.agent.llm import (AnthropicLLM, FakeLLM, GeminiLLM, LLMError, RulesLLM, estimate_cost, load_env_file, make_llm,
                           rules_diagnosis)
from src.agent.prompt import load_prompt
from src.agent.tracing import Tracer
from src.agent.validate import numbers_in_text, validate

ROOT = Path(__file__).resolve().parent.parent
THREE = "Le CPU du service est très haut. Il dépasse nettement sa valeur d'avant. Le type probable est donc cpu."


def make_window(cpu_before=1.0, cpu_now=None, extra=None):
    """Deux lignes à 60 s d'écart : le service webui perd sa mesure CPU (cpu_now=None) ou la garde."""
    d = {"epoch": [1000, 1060], "cpu_webui": [cpu_before, cpu_now], "mem_webui": [5e8, 5e8], "cpu_auth": [0.2, 0.2]}
    d.update(extra or {})
    return pd.DataFrame(d)


EVENT = {"evenement": "alarme_debut", "heure_utc": "2026-12-03T02:31:35Z", "epoch": 1060, "score": 2.5, "seuil": 0.4,
         "contributions": [{"feature": "dev_cpu_webui", "contribution": 3.21, "valeur_normalisee": 4.5, "coefficient": 0.7}]}


@pytest.fixture
def facts():
    return build_facts(EVENT, make_window(1.0, None))


def good(**over):
    base = {"service": "webui", "type": "stop", "confiance": "haute",
            "preuves": [{"id": "mesure.cpu_webui.maintenant", "valeur": None}, {"id": "mesure.cpu_webui.il_y_a_60s", "valeur": 1.0}],
            "explication": "La mesure cpu_webui a disparu. Elle valait 1 avant. Le service webui est donc arrêté."}
    base.update(over)
    return base


# ----------------------------------------------------------------------------- prompt versionné
def test_prompt_vient_d_un_fichier_versionne():
    p = load_prompt("v1")
    assert p.version == "v1" and "JSON" in p.text and len(p.sha256) == 16
    assert load_prompt("v1").sha256 == p.sha256


def test_prompt_jamais_en_dur_dans_le_code():
    for f in (ROOT / "src" / "agent").glob("*.py"):
        assert "Règles STRICTES" not in f.read_text(encoding="utf-8"), f.name


def test_prompt_version_inconnue_ou_incoherente(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        load_prompt("v999")
    import src.agent.prompt as pm
    (tmp_path / "diagnostic_v2.md").write_text("version: v3\n---\ntexte", encoding="utf-8")
    monkeypatch.setattr(pm, "PROMPTS_DIR", tmp_path)
    with pytest.raises(ValueError):
        pm.load_prompt("v2")


# ----------------------------------------------------------------------------- faits
def test_faits_mesure_disparue_est_un_fait_none(facts):
    assert facts["mesure.cpu_webui.maintenant"]["valeur"] is None
    assert facts["mesure.cpu_webui.il_y_a_60s"]["valeur"] == 1.0
    assert "mesure.cpu_auth.maintenant" not in facts           # inchangée : pas retenue
    assert facts["alarme.score"]["valeur"] == 2.5 and "contribution.dev_cpu_webui" in facts


def test_faits_arrondis_a_4_chiffres():
    f = build_facts({"score": 1.23456789}, make_window(0.123456789, 9.87654321))
    assert f["alarme.score"]["valeur"] == 1.235 and f["mesure.cpu_webui.maintenant"]["valeur"] == 9.877


def test_message_utilisateur_contient_les_faits(facts):
    msg = render_user_message(EVENT, facts)
    assert "mesure.cpu_webui.maintenant" in msg and "valeur = null" in msg


# ----------------------------------------------------------------------------- vérification : format
def test_json_valide_accepte(facts):
    v = validate(json.dumps(good()), facts)
    assert v["ok"] and v["diagnostic"]["type"] == "stop" and not v["diagnostic"]["rejete"]


def test_json_dans_un_bloc_de_code_accepte(facts):
    assert validate("```json\n" + json.dumps(good()) + "\n```", facts)["ok"]


@pytest.mark.parametrize("raw", ["bonjour", "", "[1,2]", '{"service": "webui"}'])
def test_reponse_non_conforme_devient_inconnu(facts, raw):
    v = validate(raw, facts)
    assert not v["ok"] and v["diagnostic"]["type"] == "inconnu" and v["diagnostic"]["rejete"]


@pytest.mark.parametrize("over", [{"service": "mongodb"}, {"type": "reseau"}, {"confiance": "certaine"}, {"explication": " "}])
def test_vocabulaire_hors_liste_refuse(facts, over):
    assert not validate(json.dumps(good(**over)), facts)["ok"]


def test_type_annonce_sans_preuve_refuse(facts):
    assert not validate(json.dumps(good(preuves=[])), facts)["ok"]


def test_inconnu_sans_preuve_accepte(facts):
    v = validate(json.dumps(good(service="inconnu", type="inconnu", confiance="faible", preuves=[],
                                 explication="Les faits ne suffisent pas. Je ne conclus pas. Le diagnostic est inconnu.")), facts)
    assert v["ok"] and v["diagnostic"]["type"] == "inconnu" and not v["diagnostic"]["rejete"]


def test_phrases_pas_trois_est_un_avertissement_pas_un_refus(facts):
    v = validate(json.dumps(good(explication="Une seule phrase.")), facts)
    assert v["ok"] and v["avertissements"]


# ----------------------------------------------------------------------------- vérification : AUCUNE valeur inventée
def test_valeur_de_preuve_inventee_refusee(facts):
    bad = good(preuves=[{"id": "mesure.cpu_webui.il_y_a_60s", "valeur": 7.5}])
    v = validate(json.dumps(bad), facts)
    assert not v["ok"] and v["inventees"] and v["diagnostic"]["type"] == "inconnu" and v["diagnostic"]["preuves"] == []


def test_identifiant_de_preuve_inconnu_refuse(facts):
    v = validate(json.dumps(good(preuves=[{"id": "mesure.cpu_db.maintenant", "valeur": 0.1}])), facts)
    assert not v["ok"] and v["inventees"]


def test_none_invente_refuse(facts):
    v = validate(json.dumps(good(preuves=[{"id": "mesure.cpu_webui.il_y_a_60s", "valeur": None}])), facts)
    assert not v["ok"]


def test_nombre_invente_dans_l_explication_refuse(facts):
    v = validate(json.dumps(good(explication="Le CPU valait 42 avant. Il a disparu. Le service est arrêté.")), facts)
    assert not v["ok"] and any("42" in x for x in v["inventees"])


def test_nombre_present_dans_les_faits_accepte(facts):
    assert validate(json.dumps(good(explication="Le CPU valait 1 avant. Il a disparu. Le service est arrêté.")), facts)["ok"]


def test_heure_et_identifiants_ne_comptent_pas_comme_nombres(facts):
    assert numbers_in_text("À 2026-12-03T02:31:35Z, lat95_checkout et mesure.cpu_webui.maintenant ont changé.", facts) == []
    assert numbers_in_text("valeur 0,5 puis 12", facts) == [0.5, 12.0]


def test_bool_n_est_pas_un_nombre(facts):
    assert not validate(json.dumps(good(preuves=[{"id": "mesure.cpu_webui.il_y_a_60s", "valeur": True}])), facts)["ok"]


# ----------------------------------------------------------------------------- agent + traçage
def test_agent_cas_nominal_et_trace(tmp_path):
    f = tmp_path / "traces.jsonl"
    llm = FakeLLM(good())
    d = DiagnosticAgent(llm, tracer=Tracer(trace_file=f)).diagnose(EVENT, make_window(1.0, None), tags={"incident": "x"})
    assert d.ok and d.diagnostic["service"] == "webui" and len(llm.calls) == 1
    line = json.loads(f.read_text(encoding="utf-8").splitlines()[0])
    a = line["attributs"]
    assert a["prompt_version"] == "v1" and a["fournisseur"] == "fake" and a["incident"] == "x" and a["reponse_valide"] is True
    assert {"tokens_entree", "tokens_sortie", "cout_estime_usd"} <= set(a) and line["duree_s"] >= 0
    assert "mesure.cpu_webui.maintenant" in json.dumps(line["entree"]) and line["sortie"]["reponse_brute"]


def test_agent_valeur_inventee_donne_inconnu_et_trace_l_alerte(tmp_path):
    f = tmp_path / "t.jsonl"
    bad = good(preuves=[{"id": "mesure.cpu_webui.il_y_a_60s", "valeur": 99}])
    d = DiagnosticAgent(FakeLLM(bad), tracer=Tracer(trace_file=f)).diagnose(EVENT, make_window(1.0, None))
    assert not d.ok and d.diagnostic["type"] == "inconnu" and len(d.inventees) == 1
    a = json.loads(f.read_text(encoding="utf-8"))["attributs"]
    assert a["reponse_valide"] is False and a["valeurs_inventees"] == 1


def test_agent_llm_en_erreur_ne_leve_pas(tmp_path):
    f = tmp_path / "t.jsonl"
    d = DiagnosticAgent(FakeLLM(LLMError("réseau coupé")), tracer=Tracer(trace_file=f)).diagnose(EVENT, make_window())
    assert not d.ok and d.diagnostic["type"] == "inconnu" and "réseau coupé" in d.llm_error
    assert json.loads(f.read_text(encoding="utf-8"))["erreur"] == "réseau coupé"


def test_agent_reponse_inconnu_geree(tmp_path):
    ans = good(service="inconnu", type="inconnu", confiance="faible", preuves=[],
               explication="Les faits ne suffisent pas. Je ne conclus pas. Le diagnostic est inconnu.")
    d = DiagnosticAgent(FakeLLM(ans)).diagnose(EVENT, make_window())
    assert d.ok and d.diagnostic["type"] == "inconnu" and not d.diagnostic["rejete"]


def test_tracage_en_panne_ne_casse_pas_le_diagnostic(tmp_path):
    blocker = tmp_path / "fichier"
    blocker.write_text("x")
    t = Tracer(trace_file=blocker / "sous" / "t.jsonl")          # impossible : « fichier » n'est pas un dossier
    d = DiagnosticAgent(FakeLLM(good()), tracer=t).diagnose(EVENT, make_window(1.0, None))
    assert d.ok and t.errors


def test_mlflow_sans_uri_retombe_sur_le_local(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    t = Tracer(trace_file=tmp_path / "t.jsonl", mlflow_enabled=True)
    assert not t.mlflow_enabled and t.errors


def test_cout_estime():
    assert estimate_cost("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert estimate_cost("modele-inconnu", 10, 10) == 0.0


# ----------------------------------------------------------------------------- fournisseurs
class _Usage:
    input_tokens, output_tokens = 1000, 200


class _Block:
    type, text = "text", "{}"


class _Msg:
    content, usage, stop_reason = [_Block()], _Usage(), "end_turn"


class _Client:
    def __init__(self, msg):
        self.messages = self
        self.msg, self.kwargs = msg, None

    def create(self, **kw):
        self.kwargs = kw
        return self.msg


def test_anthropic_llm_lit_tokens_et_cout():
    c = _Client(_Msg())
    r = AnthropicLLM(client=c).complete("sys", "user")
    assert (r.input_tokens, r.output_tokens) == (1000, 200) and r.cost_usd == pytest.approx(0.0002)
    assert c.kwargs["model"] == "claude-haiku-5-5" and "temperature" not in c.kwargs


def test_anthropic_llm_refus_leve_une_erreur():
    m = _Msg()
    m.stop_reason = "refusal"
    with pytest.raises(LLMError):
        AnthropicLLM(client=_Client(m)).complete("s", "u")


def test_anthropic_sans_cle_message_clair(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM().complete("s", "u")


def test_env_file_ne_retourne_que_des_noms_et_n_ecrase_pas(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# c\nANTHROPIC_API_KEY=secret-valeur\nDEJA=non\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("DEJA", "oui")
    names = load_env_file(env)
    assert names == ["ANTHROPIC_API_KEY"] and os.environ["ANTHROPIC_API_KEY"] == "secret-valeur" and os.environ["DEJA"] == "oui"
    monkeypatch.delenv("ANTHROPIC_API_KEY")


def test_make_llm():
    assert make_llm("rules").provider == "rules" and make_llm("ollama").provider == "ollama"
    with pytest.raises(ValueError):
        make_llm("gpt")


def test_regles_stop_et_inconnu():
    f = build_facts(EVENT, make_window(1.0, None))
    d = rules_diagnosis({k: v["valeur"] for k, v in f.items()})
    assert (d["service"], d["type"]) == ("webui", "stop")
    # la réponse des règles passe la vérification anti-invention, comme celle d'un LLM
    user = render_user_message(EVENT, f)
    assert validate(RulesLLM().complete("", user).text, f)["ok"]
    nothing = rules_diagnosis({"alarme.score": 1.0})
    assert nothing["type"] == "inconnu" and nothing["preuves"] == []


# ----------------------------------------------------------------------------- jeu d'évaluation et scripts
def test_evalset_refuse_test_externe_et_train():
    for bad in ("test_externe", "train", "demo-x"):
        with pytest.raises(ValueError):
            evalset.build_eval_cases(pd.DataFrame(), (bad,))


def test_premiere_alarme_k_lignes_de_suite():
    s = np.array([0, 5, 5, 0, 5, 5, 5, 5])
    assert evalset.first_alarm_index(s, 1, 3) == 6 and evalset.first_alarm_index(s, 10, 3) is None


def test_verite_service_spike_est_inconnu():
    assert evalset.truth_service(float("nan")) == "inconnu" and evalset.truth_service("auth") == "auth"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_resume_du_tableau():
    ev = _load("eval_agent")
    rows = [dict(service_ok=True, type_ok=True, type_pred="stop", inventees=0, valide=True),
            dict(service_ok=False, type_ok=False, type_pred="inconnu", inventees=2, valide=False)]
    assert ev.summarize(rows) == {"n": 2, "service_ok_pct": 50.0, "type_ok_pct": 50.0, "inconnu_pct": 50.0,
                                  "inventees_pct": 50.0, "rejetees_pct": 50.0}


def test_demo_derniere_alarme():
    demo = _load("demo_agent")
    ev = [{"evenement": "alarme_debut", "epoch": 5}, {"evenement": "alarme_fin", "epoch": 9}, {"evenement": "alarme_debut", "epoch": 7}]
    assert demo.latest_alarm_start(ev)["epoch"] == 7 and demo.latest_alarm_start([]) is None


def test_aucune_cle_dans_le_code():
    for f in list((ROOT / "src" / "agent").rglob("*")) + [ROOT / "scripts" / "demo_agent.py", ROOT / "scripts" / "eval_agent.py"]:
        if f.is_file() and f.suffix in (".py", ".md"):
            assert "sk-ant" not in f.read_text(encoding="utf-8"), f


# ----------------------------------------------------------------------------- Gemini (requête simulée, sans réseau)
class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, *a):
        return json.dumps(self.payload).encode()


def _gemini(payload, seen=None):
    def opener(req, timeout=None):
        if seen is not None:
            seen.append(req)
        return _Resp(payload)
    return GeminiLLM(opener=opener)


def test_gemini_lit_texte_tokens_et_cout(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "cle-de-test")
    seen = []
    payload = {"candidates": [{"content": {"parts": [{"text": "{"}, {"text": "}"}]}}],
               "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 150, "thoughtsTokenCount": 50}}
    r = _gemini(payload, seen).complete("sys", "user")
    assert r.text == "{}" and (r.input_tokens, r.output_tokens) == (1000, 200) and r.cost_usd > 0
    req = seen[0]
    assert "cle-de-test" not in req.full_url and req.get_header("X-goog-api-key") == "cle-de-test"
    assert json.loads(req.data)["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_sans_cle_ou_sans_reponse(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        GeminiLLM().complete("s", "u")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    with pytest.raises(LLMError, match="rien répondu"):
        _gemini({"promptFeedback": {"blockReason": "SAFETY"}}).complete("s", "u")


def test_gemini_erreur_http_sans_fuite_de_cle(monkeypatch):
    import io
    import urllib.error
    monkeypatch.setenv("GEMINI_API_KEY", "cle-secrete-xyz")

    def opener(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, io.BytesIO(b""))
    with pytest.raises(LLMError) as e:
        GeminiLLM(opener=opener).complete("s", "u")
    assert "403" in str(e.value) and "cle-secrete-xyz" not in str(e.value)


def test_make_llm_gemini():
    assert make_llm("gemini").provider == "gemini"
