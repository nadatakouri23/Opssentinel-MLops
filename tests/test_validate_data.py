"""Validation des données avant entraînement : chaque contrôle doit RÉELLEMENT échouer quand la règle est violée."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.validation.data_checks import (NAN_TOLERANCE, build_profile, load_profile, run_checks, summary)

ROOT = Path(__file__).resolve().parent.parent
FEATS = ["cpu_a", "mem_a", "rps_a"]
SHA = "abcd1234abcd1234"


def make_df():
    """40 lignes : 4 segments (2 train, 1 val, 1 test), un incident par split, quelques NaN normaux."""
    rows = []
    plan = [(0, "train", None), (1, "train", "i1"), (2, "val", "i2"), (3, "test", "i3")]
    epoch = 1_800_000_000
    for seg, split, inc in plan:
        for k in range(10):
            anomaly = int(inc is not None and k >= 5)
            rows.append({"timestamp": pd.Timestamp("2026-01-01", tz="UTC"), "epoch": epoch, "campaign_id": "main-1",
                         "split": split, "segment_id": seg, "y_anomaly": anomaly,
                         "y_type": "cpu" if anomaly else "normal", "y_service": "", "y_incident_id": inc if anomaly else "",
                         "cpu_a": float(k), "mem_a": 1.0 + k, "rps_a": np.nan if k == 0 else 2.0})
            epoch += 5
    return pd.DataFrame(rows)


def make_manifest(df):
    counts = df.groupby(["split", "y_type"]).size()
    per = {}
    for (s, t), n in counts.items():
        per.setdefault(s, {})[t] = int(n)
    return {"name": "dataset_test", "colonnes": {"meta": ["timestamp", "epoch", "campaign_id"],
                                                 "labels": ["y_anomaly", "y_type", "y_service"], "features": FEATS},
            "lignes_utilisables": len(df), "lignes_par_split_et_type": per,
            "controles": [{"controle": "x", "ok": True, "detail": ""}], "avertissements": []}


def failed(df, manifest=None, profile=None, sha=SHA):
    manifest = manifest or make_manifest(make_df())
    profile = profile or build_profile(make_df(), manifest, SHA)
    return [c.name for c in run_checks(df, manifest, profile, sha) if not c.ok]


def test_des_donnees_correctes_passent_tous_les_controles():
    df = make_df()
    checks = run_checks(df, make_manifest(df), build_profile(df, make_manifest(df), SHA), SHA)
    assert all(c.ok for c in checks), [c for c in checks if not c.ok]
    assert summary(checks)["ok"] is True and len(checks) >= 15


def test_des_nan_normaux_ne_font_pas_echouer():
    """Le jeu contient environ 4 % de NaN normaux : zéro NaN n'est PAS exigé."""
    df = make_df()
    assert df[FEATS].isna().any().any()
    assert failed(df) == []


def test_une_derive_du_taux_de_nan_est_detectee_mais_pas_une_petite_variation():
    df = make_df()
    assert failed(df.assign(rps_a=np.where(df.index % 2 == 0, np.nan, 2.0))) == \
        [f"taux de NaN de chaque colonne = celui du profil (± {NAN_TOLERANCE:.3f})"]
    bigger = make_df()
    big_profile = build_profile(make_df(), make_manifest(make_df()), SHA)
    big_profile["taux_nan"]["rps_a"] += NAN_TOLERANCE / 2        # sous la tolérance : accepté
    assert failed(bigger, profile=big_profile) == []
    big_profile["taux_nan"]["rps_a"] += NAN_TOLERANCE            # au-delà : refusé
    assert len(failed(bigger, profile=big_profile)) == 1


def test_une_valeur_infinie_est_refusee():
    df = make_df(); df.loc[3, "cpu_a"] = np.inf
    assert "aucune valeur infinie" in failed(df)


def test_un_incident_dans_deux_splits_est_refuse_mais_pas_une_campagne():
    df = make_df()
    assert df.campaign_id.nunique() == 1 and df.split.nunique() == 3     # une campagne dans plusieurs splits : permis
    assert failed(df) == []
    leak = make_df(); leak.loc[leak.segment_id == 3, "y_incident_id"] = leak.loc[leak.segment_id == 3, "y_incident_id"].replace("i3", "i1")
    assert "aucun incident dans deux splits" in failed(leak)


def test_un_segment_dans_deux_splits_est_refuse():
    df = make_df(); df.loc[df.index[-3:], "split"] = "train"
    assert "aucun segment dans deux splits" in failed(df)


def test_sessions_de_demonstration_et_session_externe_refusees():
    demo = make_df(); demo.loc[0, "campaign_id"] = "demo-boucle-1"
    assert "aucune session de démonstration (demo-…) ni session externe" in failed(demo)
    ext = make_df(); ext.loc[ext.split == "test", "split"] = "test_externe"
    names = failed(ext)
    assert "aucune session de démonstration (demo-…) ni session externe" in names
    assert "splits = train, val, test (rien d'autre)" in names


def test_une_classe_absente_de_val_est_refusee():
    df = make_df(); df.loc[df.split == "val", ["y_anomaly", "y_type", "y_incident_id"]] = [0, "normal", ""]
    assert "les deux classes (normal et anomalie) sont dans val" in failed(df)


def test_etiquette_inconnue_et_epoch_en_double_refuses():
    df = make_df(); df.loc[0, "y_anomaly"] = 2
    assert "étiquettes y_anomaly = 0 ou 1" in failed(df)
    dup = make_df(); dup.loc[1, "epoch"] = dup.loc[0, "epoch"]
    assert "pas d'epoch en double" in failed(dup)


def test_empreinte_lignes_et_colonnes_sont_controlees():
    df = make_df()
    assert "empreinte du fichier = celle du profil" in failed(df, sha="0000000000000000")
    assert "nombre de lignes = celui du manifeste" in failed(df.iloc[:-1])
    assert failed(df.drop(columns=["mem_a"])) == ["colonnes attendues présentes"]     # s'arrête : rien d'autre à vérifier


def test_les_comptes_par_split_et_type_du_manifeste_sont_controles():
    df = make_df(); df.loc[df.index[0], "y_type"] = "cpu"
    assert "lignes par split et par type = celles du manifeste" in failed(df)


def test_un_controle_du_manifeste_en_echec_est_refuse():
    df = make_df(); m = make_manifest(df); m["controles"][0]["ok"] = False
    assert "les contrôles internes du manifeste sont tous réussis" in failed(df, manifest=m, profile=build_profile(df, m, SHA))


def test_un_profil_qui_ne_couvre_pas_les_features_est_refuse():
    df = make_df(); prof = build_profile(df, make_manifest(df), SHA); prof["taux_nan"].pop("cpu_a")
    assert "le profil couvre exactement les features du manifeste" in failed(df, profile=prof)


# ----------------------------------------------------------------------------- vrai jeu de données (si présent)
DATA = ROOT / "data" / "processed" / "dataset_v2.parquet"
MANIFEST = ROOT / "data" / "processed" / "dataset_v2.manifest.json"
PROFILE = ROOT / "src" / "validation" / "profiles" / "dataset_v2.profile.json"


def test_le_profil_de_dataset_v2_est_versionne_et_complet():
    prof = load_profile(PROFILE)
    assert prof["dataset"] == "dataset_v2" and prof["sha256_16"] == "46ea9b046008da80" and prof["lignes"] == 4165
    assert len(prof["taux_nan"]) == 64 and 0.0 < np.mean(list(prof["taux_nan"].values())) < 0.1


@pytest.mark.skipif(not (DATA.exists() and MANIFEST.exists()), reason="données absentes : lancer `dvc pull`")
def test_dataset_v2_passe_la_validation():
    from src.validation.data_checks import sha256_16
    df, man = pd.read_parquet(DATA), json.loads(MANIFEST.read_text(encoding="utf-8"))
    checks = run_checks(df, man, load_profile(PROFILE), sha256_16(DATA))
    assert [c for c in checks if not c.ok] == []
    mutated = copy.deepcopy(df); mutated.loc[mutated.index[:40], "cpu_auth"] = np.inf
    assert any(not c.ok for c in run_checks(mutated, man, load_profile(PROFILE), sha256_16(DATA)))


def test_validate_data_ecrit_le_profil_une_seule_fois(tmp_path):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import validate_data
    df = make_df(); data = tmp_path / "dataset_test.parquet"; df.to_parquet(data)
    (tmp_path / "dataset_test.manifest.json").write_text(json.dumps(make_manifest(df)), encoding="utf-8")
    prof = tmp_path / "p.json"
    assert validate_data.main(["--data", str(data), "--profile", str(prof), "--write-profile"]) == 0
    with pytest.raises(SystemExit):                         # jamais écrasé
        validate_data.main(["--data", str(data), "--profile", str(prof), "--write-profile"])
    assert validate_data.main(["--data", str(data), "--profile", str(prof), "--json-out", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["ok"] is True
    df.loc[0, "cpu_a"] = np.inf; df.to_parquet(data)
    assert validate_data.main(["--data", str(data), "--profile", str(prof)]) == 1
