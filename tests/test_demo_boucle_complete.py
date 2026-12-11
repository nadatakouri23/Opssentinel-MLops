"""La démonstration de la boucle complète : scénario, analyse des mesures, remise en état et garde-fous.

Aucun test ne lance d'incident ni ne touche à Docker : l'exécution est simulée (horloge et injection factices).
"""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import demo_boucle_complete as d  # noqa: E402

SOURCE = (ROOT / "scripts" / "demo_boucle_complete.py").read_text(encoding="utf-8")


def sample(t, alarm, g=None, pred=None):
    return {"t": float(t), "alarm": alarm, "pred": pred, "score": None, "g_alarme": g}


# ----------------------------------------------------------------- scénario
def test_scenario_ordre_et_duree():
    assert [i["type"] for i in d.SCENARIO] == ["memory_leak", "stop", "cpu", "spike"]
    assert d.plan_duration() <= 45 * 60
    assert d.NORMAL_S >= 240 and d.WARMUP_S >= 300


def test_identifiant_de_campagne_demo():
    assert d.new_campaign_id(0).startswith("demo-")
    assert re.fullmatch(r"demo-\d{8}T\d{6}Z", d.new_campaign_id())


# ----------------------------------------------------------------- lecture des métriques
def test_lecture_des_metriques():
    text = ("# HELP x y\nopssentinel_alarm 1.0\nopssentinel_last_score NaN\n"
            'opssentinel_build_info{image_sha="abc123"} 1.0\n')
    assert d.metric_value(text, "opssentinel_alarm") == 1.0
    assert d.metric_value(text, "opssentinel_last_score") is None     # NaN : pas de score
    assert d.metric_value(text, "opssentinel_absente") is None
    assert d.image_sha(text) == "abc123"


# ----------------------------------------------------------------- analyse
def test_detection_et_delai():
    s = [sample(t, 0) for t in range(0, 100, 5)] + [sample(t, 1, pred=t - 2) for t in range(100, 160, 5)] + [sample(t, 0) for t in range(160, 200, 5)]
    r = d.detect(s, start=90, until=200)
    assert r["detecte"] and r["alarme_epoch"] == 98 and r["delai_s"] == 8 and not r["alarme_deja_active"]


def test_panne_non_detectee():
    s = [sample(t, 0) for t in range(0, 300, 5)]
    assert d.detect(s, 100, 200)["detecte"] is False


def test_alarme_deja_active_avant_la_panne_ne_compte_pas():
    s = [sample(t, 1) for t in range(0, 140, 5)] + [sample(t, 0) for t in range(140, 300, 5)]
    r = d.detect(s, start=100, until=250)
    assert r["detecte"] is False and r["alarme_deja_active"] is True


def test_etat_grafana_pire_et_delai_avant_firing():
    s = [sample(t, 1, g="inactive") for t in range(100, 130, 10)] + [sample(130, 1, "pending"), sample(140, 1, "firing"), sample(150, 1, "firing")]
    g = d.grafana_window(s, 100, 200)
    assert g == {"pire": "firing", "delai_firing_s": 40}
    assert d.grafana_window([sample(100, 0, "inactive")], 100, 200)["pire"] == "inactive"
    assert d.grafana_window([], 100, 200) == {"pire": None, "delai_firing_s": None}


def phases_two():
    return [{"kind": "warmup", "start": 0, "end": 300},
            {"kind": "normal", "start": 300, "end": 540, "after_incident": False},
            {"kind": "incident", "index": 1, "type": "stop", "service": "recommender", "duration": 90, "value": None,
             "status": "ok", "start": 540, "end": 630, "recovered": 640, "recovery_seconds": "10", "side_effects": ""},
            {"kind": "normal", "start": 640, "end": 900, "after_incident": True}]


def test_fenetres_comptees_excluent_chauffe_et_queue_de_panne():
    assert d.counted_windows(phases_two()) == [(300, 540), (640 + d.EXCLUDE_AFTER_S, 900)]


def test_fausses_alarmes_comptees_seulement_en_periode_normale():
    s = [sample(t, 0) for t in range(0, 1000, 5)]
    for t in range(100, 130, 5):      # pendant la chauffe : ignorée
        s[t // 5] = sample(t, 1)
    for t in range(400, 430, 5):      # fausse alarme en période normale
        s[t // 5] = sample(t, 1)
    for t in range(560, 600, 5):      # pendant la panne : pas une fausse alarme
        s[t // 5] = sample(t, 1)
    for t in range(660, 680, 5):      # queue de panne (90 s exclues) : ignorée
        s[t // 5] = sample(t, 1)
    fa = d.false_alarms(s, d.counted_windows(phases_two()))
    assert len(fa) == 1 and fa[0]["alarme_epoch"] == 400 and not fa[0]["queue"]


def test_rapport_complet_et_panne_sautee():
    ph = phases_two() + [{"kind": "incident", "index": 2, "type": "memory_leak", "service": "recommender", "duration": 180,
                          "value": None, "status": "sautee", "skip": {"available_mb": 900, "required_mb": 2100}, "start": 1, "end": 1}]
    s = [sample(t, 1 if 545 <= t < 600 else 0, g="firing" if 600 <= t < 640 else "inactive") for t in range(0, 1000, 5)]
    rep = d.build_report(ph, s)
    assert rep["incidents"][0]["detecte"] is True and rep["incidents"][0]["delai_s"] == 5
    assert rep["incidents"][0]["grafana_pire"] == "firing"
    assert rep["incidents"][1]["detecte"] is None
    md = d.render_markdown(rep, "demo-x", 0, 1000, "terminée", "abc")
    assert "sautée" in md and "demo-x" in md and "ne servent ni à entraîner" in md and "1 sur 1" in md


# ----------------------------------------------------------------- déroulement simulé
class FakeClock:
    def __init__(self):
        self.t = 10_000.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 0.001)


def label(clock, item, status="ok"):
    start = clock.t
    clock.t += item["duration"]
    return {"start_epoch": start, "restore_epoch": clock.t, "recovered_epoch": clock.t + 5, "recovery_seconds": "5",
            "status": status, "side_effects": ""}


def make_demo(runner_fn, resets):
    clock = FakeClock()
    demo = d.Demo(lambda item: runner_fn(clock, item), lambda: resets.append(clock.t), lambda: [], log=lambda m: None, clock=clock)
    return demo, clock


def test_deroulement_normal_appelle_reset_et_couvre_les_4_pannes():
    resets = []
    demo, _ = make_demo(lambda c, i: (0, label(c, i), None), resets)
    assert demo.run() == "terminée"
    assert len(resets) == 1
    assert [p["type"] for p in demo.phases if p["kind"] == "incident"] == ["memory_leak", "stop", "cpu", "spike"]
    normals = [p for p in demo.phases if p["kind"] == "normal"]
    assert len(normals) == 5 and all(p["end"] > p["start"] for p in normals)


def test_reset_appele_apres_une_erreur():
    resets = []

    def boom(c, i):
        raise RuntimeError("panne du script")
    demo, _ = make_demo(boom, resets)
    assert "panne du script" in demo.run()
    assert len(resets) == 1


def test_reset_appele_apres_ctrl_c():
    resets = []

    def ctrl_c(c, i):
        raise KeyboardInterrupt
    demo, _ = make_demo(ctrl_c, resets)
    assert "Ctrl+C" in demo.run()
    assert len(resets) == 1
    assert any(p["kind"] == "normal" for p in demo.phases)       # la période en cours est conservée


def test_fuite_refusee_est_sautee_et_la_demo_continue():
    resets, called = [], []

    def runner(c, i):
        called.append(i["type"])
        if i["type"] == "memory_leak":
            return d.ii.EXIT_NO_MEMORY, None, {"reason": "memoire_insuffisante", "available_mb": 900, "required_mb": 2100}
        return 0, label(c, i), None
    demo, _ = make_demo(runner, resets)
    assert demo.run() == "terminée"
    assert called == ["memory_leak", "stop", "cpu", "spike"]
    skipped = [p for p in demo.phases if p["kind"] == "incident" and p["status"] == "sautee"]
    assert len(skipped) == 1 and skipped[0]["skip"]["available_mb"] == 900
    assert any("sautée" in n for n in demo.notes)


def test_seul_le_refus_de_memoire_est_tolere():
    mem = {"reason": "memoire_insuffisante"}
    assert d.leak_refused({"type": "stop"}, d.ii.EXIT_NO_MEMORY, None, mem) is None            # autre type
    assert d.leak_refused({"type": "memory_leak"}, 1, None, mem) is None                      # autre code
    assert d.leak_refused({"type": "memory_leak"}, d.ii.EXIT_NO_MEMORY, {"x": 1}, mem) is None  # étiquette écrite
    assert d.leak_refused({"type": "memory_leak"}, d.ii.EXIT_NO_MEMORY, None, None) is None     # pas de fichier de refus
    assert d.leak_refused({"type": "memory_leak"}, d.ii.EXIT_NO_MEMORY, None, mem) == mem


def test_une_panne_non_retablie_arrete_la_demo_avec_reset():
    resets = []
    demo, _ = make_demo(lambda c, i: (0, label(c, i, status="NOT_RECOVERED"), None), resets)
    assert "NOT_RECOVERED" in demo.run()
    assert len(resets) == 1


def test_refus_hors_memoire_arrete_la_demo():
    resets = []
    demo, _ = make_demo(lambda c, i: (2, None, None), resets)
    assert "arrêtée" in demo.run()
    assert len(resets) == 1


# ----------------------------------------------------------------- garde-fous : jamais pour l'entraînement
def test_la_demo_n_ecrit_pas_sous_data_raw():
    assert d.DEMO_ROOT.parts[:2] == ("data", "demo")
    build = (ROOT / "scripts" / "build_dataset.py").read_text(encoding="utf-8")
    assert "data/demo" not in build and "demo-" not in build    # build_dataset ne lit jamais la démo
    assert "campaigns_dir.glob" in build                         # il ne lit que data/raw/campaigns/*


def test_demo_ignoree_par_git():
    assert "data/demo/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


def test_le_script_ne_touche_ni_aux_jeux_de_donnees_ni_au_test_externe():
    code = "\n".join(l for l in SOURCE.splitlines() if not l.strip().startswith("#"))
    for forbidden in ("test_externe", "--external", "dataset_v", "read_parquet", "import mlflow", "sklearn", ".fit("):
        assert forbidden not in code, forbidden
    assert "down -v" not in code and "volume" not in code.lower()


def test_les_etiquettes_vont_dans_un_fichier_separe_et_le_mot_de_passe_n_est_jamais_affiche():
    assert 'outdir / "incident_labels.csv"' in SOURCE and "incident_labels_v4" not in SOURCE
    assert "getpass.getpass" in SOURCE
    assert not re.search(r"print\([^)]*password", SOURCE)
