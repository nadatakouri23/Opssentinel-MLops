"""Contrôles d'un jeu de données AVANT tout entraînement (remplace Deepchecks, voir docs/pipeline-ml.md).

Chaque contrôle renvoie un `Check` (nom, réussi ou non, détail lisible). Rien n'est corrigé en silence :
un seul contrôle raté et le pipeline s'arrête.

Les taux de valeurs manquantes (NaN) ne sont PAS à zéro : dataset_v2 en contient environ 4 % qui sont normaux
(une mesure absente). On compare donc le taux de chaque colonne à celui d'un PROFIL de référence, avec une
petite tolérance. Le manifeste du jeu de données ne contient pas ces taux : le profil est un petit fichier JSON
versionné par Git (src/validation/profiles/), créé une seule fois avec `validate_data.py --write-profile`
à partir du jeu de données dont l'empreinte est contrôlée.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NAN_TOLERANCE = 0.005            # écart maximal admis entre le taux de NaN d'une colonne et celui du profil (0,5 point)
ALLOWED_SPLITS = {"train", "val", "test"}
STRUCTURE_COLUMNS = ["split", "segment_id", "y_incident_id", "y_type"]


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""

    def as_dict(self):
        return asdict(self)


def sha256_16(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def build_profile(df: pd.DataFrame, manifest: dict, sha: str) -> dict:
    feats = manifest["colonnes"]["features"]
    return {"dataset": manifest["name"], "sha256_16": sha, "lignes": int(len(df)),
            "taux_nan": {c: round(float(df[c].isna().mean()), 6) for c in feats}}


def run_checks(df: pd.DataFrame, manifest: dict, profile: dict, sha: str) -> list:
    """Tous les contrôles, dans l'ordre. Aucun n'est sauté si un précédent échoue (on veut la carte complète)."""
    out = []

    def add(name, ok, detail=""):
        out.append(Check(name, bool(ok), "" if ok else detail))

    cols = manifest["colonnes"]
    feats = list(cols["features"])
    needed = list(cols["meta"]) + list(cols["labels"]) + feats + STRUCTURE_COLUMNS
    missing = sorted(set(needed) - set(df.columns))

    add("empreinte du fichier = celle du profil", sha == profile["sha256_16"],
        f"fichier {sha}, profil {profile['sha256_16']}")
    add("colonnes attendues présentes", not missing, f"manquantes : {missing[:6]}")
    if missing:                                    # impossible de continuer sans les colonnes
        return out
    add("nombre de lignes = celui du manifeste", len(df) == manifest["lignes_utilisables"],
        f"{len(df)} lignes, manifeste {manifest['lignes_utilisables']}")
    non_num = [c for c in feats if not pd.api.types.is_float_dtype(df[c])]
    add("toutes les features sont numériques (décimales)", not non_num, f"autres types : {non_num[:6]}")

    num = df[feats].select_dtypes("number")
    n_inf = int(np.isinf(num.to_numpy(dtype=float)).sum())
    add("aucune valeur infinie", n_inf == 0, f"{n_inf} valeur(s) infinie(s)")

    ref = profile["taux_nan"]
    add("le profil couvre exactement les features du manifeste", sorted(ref) == sorted(feats),
        f"écart : {sorted(set(ref) ^ set(feats))[:6]}")
    gaps = {c: (float(df[c].isna().mean()), ref[c]) for c in feats if c in ref
            and abs(float(df[c].isna().mean()) - ref[c]) > NAN_TOLERANCE}
    add(f"taux de NaN de chaque colonne = celui du profil (± {NAN_TOLERANCE:.3f})", not gaps,
        "; ".join(f"{c} : {a:.3f} au lieu de {b:.3f}" for c, (a, b) in list(gaps.items())[:5]))

    splits = set(df["split"].unique())
    add("splits = train, val, test (rien d'autre)", splits == ALLOWED_SPLITS, f"trouvés : {sorted(splits)}")
    forbidden = df["campaign_id"].astype(str).str.startswith("demo-") | df["segment_id"].astype(str).str.startswith("demo-")
    add("aucune session de démonstration (demo-…) ni session externe", not forbidden.any() and "test_externe" not in splits,
        f"{int(forbidden.sum())} ligne(s)")

    add("étiquettes y_anomaly = 0 ou 1", set(df["y_anomaly"].unique()) <= {0, 1}, f"valeurs : {sorted(df['y_anomaly'].unique())}")
    for sp in ("train", "val"):
        classes = set(df.loc[df["split"] == sp, "y_anomaly"].unique())
        add(f"les deux classes (normal et anomalie) sont dans {sp}", classes == {0, 1}, f"classes : {sorted(classes)}")
    add("aucune feature entièrement vide dans train", not df.loc[df["split"] == "train", feats].isna().all().any(),
        str(list(df.loc[df["split"] == "train", feats].columns[df.loc[df["split"] == "train", feats].isna().all()])[:6]))

    # fuite : un incident ou un segment ne doit JAMAIS être dans deux splits (une campagne, elle, peut l'être)
    inc = df[df["y_anomaly"] == 1].groupby("y_incident_id")["split"].nunique()
    seg = df.groupby("segment_id")["split"].nunique()
    add("aucun incident dans deux splits", not (inc > 1).any(), f"incidents concernés : {list(inc[inc > 1].index)[:5]}")
    add("aucun segment dans deux splits", not (seg > 1).any(), f"segments concernés : {list(seg[seg > 1].index)[:5]}")
    add("pas d'epoch en double", not df["epoch"].duplicated().any(), f"{int(df['epoch'].duplicated().sum())} doublon(s)")

    expected = manifest.get("lignes_par_split_et_type", {})
    got = df.groupby(["split", "y_type"]).size()
    bad = [f"{s}/{t}: {int(got.get((s, t), 0))} au lieu de {n}" for s, d in expected.items() for t, n in d.items()
           if int(got.get((s, t), 0)) != n]
    add("lignes par split et par type = celles du manifeste", not bad, "; ".join(bad[:4]))
    ctrl = [c["controle"] for c in manifest.get("controles", []) if not c.get("ok")]
    add("les contrôles internes du manifeste sont tous réussis", not ctrl and not manifest.get("avertissements"),
        f"échecs : {ctrl[:3]}")
    return out


def summary(checks) -> dict:
    return {"ok": all(c.ok for c in checks), "controles": [c.as_dict() for c in checks]}


def load_profile(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
