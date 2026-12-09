#!/usr/bin/env python3
"""Construit le dataset d'entraînement (métriques + étiquettes) avec protection contre le data leakage.

Entrées (jamais modifiées) :
  - data/raw/prometheus_export_*.parquet (+ .meta.json)  -> métriques toutes les 5 s
  - data/raw/incident_labels_v4.csv                      -> étiquettes des incidents
  - data/raw/campaigns/*/journal.json                    -> périodes de chauffe, bornes des campagnes

Sorties (data/processed/, jamais écrasées) :
  - dataset_v1.parquet            lignes UTILISABLES seulement (une ligne = 5 s)
  - dataset_v1.manifest.json      colonnes de features, paramètres, comptages, contrôles
  - dataset_v1.incidents.csv      chaque incident : split attribué ou raison du rejet
  - dataset_v1.excluded.csv       chaque intervalle exclu et pourquoi

Protections contre le leakage (détail dans docs/dataset.md) :
  1. Séparation PAR INCIDENT ENTIER (train/val/test). Une période normale appartient au split de
     l'incident qui la suit : aucune période n'est coupée entre deux splits.
  2. Exclusion de la chauffe, des trous de mesure, et d'une marge après chaque incident
     (la latence est une fenêtre glissante : elle « garde » l'incident un moment après la fin).
  3. Un incident qui touche un trou ou une exclusion est rejeté EN ENTIER (jamais à moitié).
  4. Aucune feature dérivée des étiquettes : `locust_users_target` (reconstruite à partir de
     l'étiquette pour les spikes) n'est PAS dans le dataset.
  5. Aucune valeur inventée : les NaN restent des NaN (pas d'imputation, pas de normalisation :
     à faire à l'entraînement, calculée sur le train seul).
  6. `segment_id` : suite continue de lignes utilisables d'un même split. Les fenêtres glissantes
     de l'entraînement doivent rester DANS un segment (jamais à cheval sur deux).
  7. Contrôles d'intégrité automatiques en fin de script (le script échoue s'ils ne passent pas).
  8. VERROU test final : la campagne mixte va en entier dans le split `test_externe` et n'entre pas dans
     le tirage train/val/test (les splits des autres campagnes ne changent donc pas).

Exemples :
    python scripts/build_dataset.py --dry-run
    python scripts/build_dataset.py
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STEP = 5                     # secondes entre deux lignes (pas de l'export)
AFTER_GAP_S = 60             # après un trou de mesure : plus longue fenêtre glissante (latence 1 min)
PLAN_SLACK_S = 30            # tolérance sur la période normale planifiée (pas de variation de charge)
DEFAULT_MARGIN_S = 120       # après la fin d'un incident (2 x la plus longue fenêtre glissante)
LABEL_COLS = ["y_anomaly", "y_type", "y_service", "y_incident_id"]
META_COLS = ["timestamp", "epoch", "campaign_id", "split", "segment_id"]
# types d'incident sans signal visible dans les métriques (voir docs/incidents.md)
NO_SIGNAL_TYPES = {"memory"}
# VERROU : les campagnes dont le nom commence ainsi sont un TEST FINAL. Elles vont en entier dans
# "test_externe" : jamais d'entraînement, de choix de seuil, de paramètres ou de features dessus.
TEST_ONLY_PREFIXES = ("mixed",)
EXTERNAL_SPLIT = "test_externe"


# Noms courts (option --short-names) : seuls les NOMS changent, jamais les valeurs ni les unités.
MEASURE_NAMES = {
    "cpu_cores": "cpu",                       # cœurs
    "memory_working_set_bytes": "mem",        # octets
    "net_rx_bytes_per_s": "net_in",           # octets/s
    "net_tx_bytes_per_s": "net_out",          # octets/s
    "locust_rps": "rps",                      # requêtes/s
    "locust_errors_per_s": "err",             # erreurs/s
    "locust_latency_p50_s": "lat50",          # secondes
    "locust_latency_p95_s": "lat95",          # secondes
}
SERVICES = {"auth", "db", "image", "persistence", "recommender", "registry", "webui"}
PAGE_NAMES = {
    "/tools.descartes.teastore.webui/": "home",
    "/tools.descartes.teastore.webui/login": "login_page",
    "/loginAction [connexion]": "login",
    "/tools.descartes.teastore.webui/loginAction?logout=": "logout",
    "/tools.descartes.teastore.webui/profile": "profile",
    "/category": "category",
    "/product": "product",
    "/cartAction [ajout panier]": "cart_add",
    "/cartAction [achat]": "checkout",
}


def short_name(col: str) -> str:
    """Ancien nom -> nom court. Échoue si le nom n'est pas connu (jamais de renommage au hasard)."""
    measure, _, what = col.partition("__")
    if measure not in MEASURE_NAMES:
        sys.exit(f"Mesure inconnue pour le renommage : {col}")
    if measure.startswith("locust_"):
        if what not in PAGE_NAMES:
            sys.exit(f"Page inconnue pour le renommage : {col}")
        return f"{MEASURE_NAMES[measure]}_{PAGE_NAMES[what]}"
    if what not in SERVICES:
        sys.exit(f"Service inconnu pour le renommage : {col}")
    return f"{MEASURE_NAMES[measure]}_{what}"


def log(msg=""):
    print(msg, flush=True)


# --------------------------------------------------------------------------- chargement
def load_exports(raw_dir: Path):
    parquets = sorted(raw_dir.glob("prometheus_export_*.parquet"))
    if not parquets:
        sys.exit(f"Aucun export trouvé dans {raw_dir}")
    frames, metas = [], []
    for p in parquets:
        meta = json.loads(p.with_suffix(".meta.json").read_text(encoding="utf-8"))
        df = pd.read_parquet(p)
        frames.append(df)
        metas.append((p.name, meta))
    df = pd.concat(frames, ignore_index=True).sort_values("epoch")
    if df["epoch"].duplicated().any():
        sys.exit("Des exports se chevauchent (epoch en double) : je m'arrête plutôt que de choisir.")
    if (np.diff(df["epoch"].values) % STEP).any():
        sys.exit("Les exports ne sont pas sur la même grille de 5 s.")
    return df.reset_index(drop=True), metas


def load_campaigns(campaigns_dir: Path, metas):
    """Fenêtre de chaque campagne : de son départ à sa fin (ou à la fin de l'export si non terminée)."""
    export_end = {}
    for _, meta in metas:
        for c in meta["campaigns"]:
            export_end[c["campaign_id"]] = meta["period"]["end_epoch"]
    camps = {}
    for jf in sorted(campaigns_dir.glob("*/journal.json")):
        j = json.loads(jf.read_text(encoding="utf-8"))
        cid = j["campaign_id"]
        if cid not in export_end:
            continue  # campagne non exportée : on ne peut pas la mettre dans le dataset
        start = int(j["started_epoch"])
        if j["status"] == "completed" and j.get("ended_epoch") not in ("", None):
            end = int(j["ended_epoch"])
        else:
            end = int(export_end[cid])  # arrêtée / en cours : jamais au-delà de ce qui est exporté
        warm = [(int(w["start_epoch"]), int(w["end_epoch"])) for w in j.get("excluded_periods", [])
                if w.get("reason") == "warmup"]
        nb = {x["incident_id"]: int(x["normal_before_seconds"]) for x in j.get("plan", []) if x.get("incident_id")}
        camps[cid] = {"start": start, "end": end, "status": j["status"], "warmup": warm,
                      "normal_before": nb, "tail": int(j.get("tail_normal_seconds") or 0)}
    return camps


# --------------------------------------------------------------------------- exclusions par ligne
def runs(mask: np.ndarray, epochs: np.ndarray):
    """Intervalles [debut, fin] (epochs) des suites de True."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((int(epochs[i]), int(epochs[j])))
            i = j + 1
        else:
            i += 1
    return out


def build_flags(df: pd.DataFrame, camps: dict):
    epochs = df["epoch"].values
    n = len(df)
    infra_cols = [c for c in df.columns if c.startswith(("cpu_cores__", "memory_working_set_bytes__"))]
    locust_cols = [c for c in df.columns if c.startswith("locust_rps__")]
    if not infra_cols or not locust_cols:
        sys.exit("Colonnes cpu/mémoire ou locust_rps introuvables dans l'export.")

    flags = {}
    # dans une campagne ?  (à l'intérieur de sa fenêtre, chauffe exclue à part)
    in_camp = np.zeros(n, bool)
    camp_of = np.array([""] * n, dtype=object)
    warm = np.zeros(n, bool)
    for cid, c in camps.items():
        m = (epochs >= c["start"]) & (epochs <= c["end"])
        in_camp |= m
        camp_of[m] = cid
        for ws, we in c["warmup"]:
            warm |= (epochs >= ws) & (epochs < we)
    flags["outside_campaign"] = ~in_camp
    flags["warmup"] = warm
    flags["no_infra"] = df[infra_cols].isna().all(axis=1).values
    flags["no_locust"] = df[locust_cols].isna().all(axis=1).values
    bad = flags["no_infra"] | flags["no_locust"]
    k = AFTER_GAP_S // STEP + 1
    recent_bad = pd.Series(bad.astype(float)).rolling(k, min_periods=1).max().values.astype(bool)
    flags["after_gap"] = recent_bad & ~bad
    return flags, camp_of


# --------------------------------------------------------------------------- incidents
def load_incidents(labels_file: Path, campaign_ids):
    lab = pd.read_csv(labels_file)
    lab = lab[lab["campaign_id"].isin(campaign_ids)].copy()
    lab["start_epoch"] = lab["start_epoch"].astype(int)
    lab["restore_epoch"] = lab["restore_epoch"].astype(int)
    return lab.sort_values("start_epoch").reset_index(drop=True)


def assign_splits(valid: pd.DataFrame, seed: int, frac: float):
    """Split par incident, stratifié par type puis réparti entre services. Les incidents du pilote
    (1 par type, plan différent) vont toujours en train. Les campagnes « test final » vont en entier dans
    test_externe et sont retirées AVANT le tirage."""
    rng = random.Random(seed)
    split = {}
    for iid, camp in zip(valid["incident_id"], valid["campaign_id"]):
        if camp.startswith(TEST_ONLY_PREFIXES):
            split[iid] = EXTERNAL_SPLIT
        elif camp.startswith("pilot"):
            split[iid] = "train"
    drawn = ~valid["campaign_id"].str.startswith(("pilot",) + TEST_ONLY_PREFIXES)
    for typ, g in valid[drawn].groupby("type"):
        by_service = {}
        for iid, svc in sorted(zip(g["incident_id"], g["service"])):
            by_service.setdefault(svc, []).append(iid)
        for lst in by_service.values():
            rng.shuffle(lst)
        services = sorted(by_service)
        rng.shuffle(services)
        order = []
        while any(by_service.values()):          # un incident de chaque service à tour de rôle
            for s in services:
                if by_service[s]:
                    order.append(by_service[s].pop())
        n = len(order)
        n_each = max(1, round(frac * n)) if n >= 3 else 0
        for i, iid in enumerate(order):
            split[iid] = "test" if i < n_each else "val" if i < 2 * n_each else "train"
    return split


# --------------------------------------------------------------------------- principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--labels", default="data/raw/incident_labels_v4.csv")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--name", default="dataset_v1", help="préfixe des fichiers de sortie")
    ap.add_argument("--margin", type=int, default=DEFAULT_MARGIN_S,
                    help="secondes exclues après la fin de chaque incident (défaut %(default)s)")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--holdout-fraction", type=float, default=0.2,
                    help="part de chaque type d'incident en val, et autant en test (défaut %(default)s)")
    ap.add_argument("--include-no-signal-types", action="store_true",
                    help="garde les incidents de type 'memory' (sans signal visible) comme anomalies")
    ap.add_argument("--short-names", action="store_true",
                    help="noms de features courts (cpu_webui, lat95_product...) + fichier de correspondance")
    ap.add_argument("--dry-run", action="store_true", help="calcule et affiche tout, n'écrit rien")
    args = ap.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    targets = {k: out / f"{args.name}{ext}" for k, ext in
               {"data": ".parquet", "manifest": ".manifest.json",
                "incidents": ".incidents.csv", "excluded": ".excluded.csv"}.items()}
    if args.short_names:
        targets["columns"] = out / f"{args.name}.columns.csv"
    if not args.dry_run:
        existing = [str(p) for p in targets.values() if p.exists()]
        if existing:
            sys.exit("Fichier déjà présent, je n'écrase jamais : " + ", ".join(existing)
                     + "\nChoisis un autre --name (ex. dataset_v2).")

    df, metas = load_exports(raw)
    camps = load_campaigns(raw / "campaigns", metas)
    inc = load_incidents(Path(args.labels), camps.keys())
    epochs = df["epoch"].values
    flags, camp_of = build_flags(df, camps)
    row_idx = {int(e): i for i, e in enumerate(epochs)}

    # ---- 1. validité de chaque incident (tout ou rien)
    reasons, kept = {}, []
    for _, r in inc.iterrows():
        iid, s, e = r["incident_id"], int(r["start_epoch"]), int(r["restore_epoch"])
        zone_end = e + args.margin
        grid = np.arange(s - s % STEP + (STEP if s % STEP else 0), zone_end + 1, STEP)
        why = None
        if r["status"] != "ok":
            why = f"statut_{r['status']}"
        elif r["type"] in NO_SIGNAL_TYPES and not args.include_no_signal_types:
            why = "sans_signal_visible"
        else:
            idx = [row_idx.get(int(t)) for t in grid]
            if any(i is None for i in idx):
                why = "mesures_absentes"
            else:
                idx = np.array(idx)
                for name in ("outside_campaign", "warmup", "no_infra", "no_locust", "after_gap"):
                    if flags[name][idx].any():
                        why = f"touche_{name}"
                        break
        reasons[iid] = why
        if why is None:
            kept.append(iid)
    # chevauchement : un incident qui démarre dans la marge du précédent valide est rejeté
    prev_end = None
    for _, r in inc.iterrows():
        iid = r["incident_id"]
        if reasons[iid] is None:
            if prev_end is not None and int(r["start_epoch"]) < prev_end:
                reasons[iid] = "chevauche_incident_precedent"
            else:
                prev_end = int(r["restore_epoch"]) + args.margin
    valid = inc[inc["incident_id"].map(lambda i: reasons[i] is None)].copy()
    split_of = assign_splits(valid, args.seed, args.holdout_fraction)

    # ---- 2. état de chaque ligne
    n = len(df)
    excl = np.array([""] * n, dtype=object)

    def mark(mask, why):
        excl[mask & (excl == "")] = why

    for name in ("outside_campaign", "warmup", "no_infra", "no_locust", "after_gap"):
        mark(flags[name], name)
    y_anom = np.zeros(n, np.int8)
    y_type = np.array(["normal"] * n, dtype=object)
    y_svc = np.array([""] * n, dtype=object)
    y_iid = np.array([""] * n, dtype=object)
    row_split = np.array([""] * n, dtype=object)
    for _, r in inc.iterrows():
        iid, s, e = r["incident_id"], int(r["start_epoch"]), int(r["restore_epoch"])
        in_inc = (epochs >= s) & (epochs < e)
        in_margin = (epochs >= e) & (epochs <= e + args.margin)
        if reasons[iid] is None:
            y_anom[in_inc] = 1
            y_type[in_inc], y_svc[in_inc], y_iid[in_inc] = r["type"], r["service"], iid
            row_split[in_inc] = split_of[iid]
            mark(in_margin, "marge_apres_incident")
        else:
            mark(in_inc | in_margin, "incident_rejete_" + reasons[iid])
    # normal : seulement la période normale PLANIFIÉE par la campagne (journal : normal_before_seconds
    # avant chaque incident, + la queue de fin). Le reste (campagne interrompue, outils relancés à la
    # main, charge non pilotée) n'est pas fiable comme « normal ».
    planned = np.zeros(n, bool)
    for cid, c in camps.items():
        ex = inc[inc["campaign_id"] == cid]
        for _, r in ex.iterrows():
            nb = c["normal_before"].get(r["incident_id"])
            if nb is not None:
                planned |= (epochs >= int(r["start_epoch"]) - nb - PLAN_SLACK_S) & (epochs < int(r["start_epoch"]))
        if len(ex):
            last = int(ex["restore_epoch"].max())
            planned |= (epochs >= last) & (epochs <= last + c["tail"] + PLAN_SLACK_S)
    mark((y_anom == 0) & ~planned, "hors_periode_normale_planifiee")
    # normal : appartient au split du prochain incident valide de la MÊME campagne (sinon du précédent)
    for cid in camps:
        v = valid[valid["campaign_id"] == cid].sort_values("start_epoch")
        if v.empty:
            continue
        starts = v["start_epoch"].values
        splits = np.array([split_of[i] for i in v["incident_id"]])
        m = (camp_of == cid) & (y_anom == 0) & (excl == "")
        pos = np.searchsorted(starts, epochs[m], side="right")   # 1er incident qui commence après la ligne
        pos = np.minimum(pos, len(starts) - 1)
        row_split[m] = splits[pos]
    usable = (excl == "") & (row_split != "")
    mark(~usable & (excl == ""), "sans_incident_valide_dans_campagne")
    usable = excl == ""

    # ---- 3. segments : suites continues (5 s) de lignes utilisables d'un même split et campagne
    seg = np.full(n, -1, np.int64)
    sid, prev = -1, None
    for i in range(n):
        if not usable[i]:
            prev = None
            continue
        key = (row_split[i], camp_of[i], int(epochs[i]))
        if prev is None or key[0] != prev[0] or key[1] != prev[1] or key[2] - prev[2] != STEP:
            sid += 1
        seg[i] = sid
        prev = key

    # ---- 4. features : toutes les colonnes de mesure sauf méta et users_target (dérivée des étiquettes)
    feature_cols = [c for c in df.columns if c not in ("timestamp", "epoch", "locust_users_target")]
    ds = df.loc[usable, ["timestamp", "epoch"] + feature_cols[0:0]].copy()
    ds = pd.concat([df.loc[usable, ["timestamp", "epoch"]],
                    pd.DataFrame({"campaign_id": camp_of[usable], "split": row_split[usable],
                                  "segment_id": seg[usable],
                                  "y_anomaly": y_anom[usable], "y_type": y_type[usable],
                                  "y_service": y_svc[usable], "y_incident_id": y_iid[usable]},
                                 index=df.index[usable]),
                    df.loc[usable, feature_cols]], axis=1).reset_index(drop=True)

    # ---- 5. contrôles d'intégrité
    checks = []

    def check(name, ok, detail=""):
        checks.append({"controle": name, "ok": bool(ok), "detail": detail})

    inc_split = {i: split_of[i] for i in valid["incident_id"]}
    per_inc = ds[ds["y_incident_id"] != ""].groupby("y_incident_id")["split"].nunique()
    check("chaque incident est dans un seul split", (per_inc == 1).all())
    check("split des lignes = split de l'incident",
          all(inc_split[i] == s for i, s in ds.loc[ds["y_incident_id"] != "", ["y_incident_id", "split"]].values))
    seg_n = ds.groupby("segment_id")[["split", "campaign_id"]].nunique()
    check("chaque segment : un seul split et une seule campagne", (seg_n == 1).all().all())
    d = ds.groupby("segment_id")["epoch"].diff().dropna()
    check("segments continus (pas de 5 s)", (d == STEP).all())
    check("pas d'epoch en double", not ds["epoch"].duplicated().any())
    check("aucune ligne de chauffe", not any(
        ((ds["epoch"] >= ws) & (ds["epoch"] < we)).any() for c in camps.values() for ws, we in c["warmup"]))
    zones = [(int(r["start_epoch"]), int(r["restore_epoch"]) + args.margin) for _, r in inc.iterrows()]
    inc_rows = np.zeros(len(ds), bool)
    for s, e in zones:
        inc_rows |= ((ds["epoch"] >= s) & (ds["epoch"] <= e)).values
    normal_in_zone = inc_rows & (ds["y_anomaly"].values == 0)
    check("aucune ligne 'normale' dans la zone incident+marge", not normal_in_zone.any(),
          f"{int(normal_in_zone.sum())} ligne(s)")
    anom = ds[ds["y_anomaly"] == 1]
    ok_anom = all(
        inc.loc[inc["incident_id"] == i, "start_epoch"].iloc[0] <= e < inc.loc[inc["incident_id"] == i, "restore_epoch"].iloc[0]
        for i, e in anom[["y_incident_id", "epoch"]].values[::max(1, len(anom) // 500)])
    check("anomalies seulement entre début et fin d'incident", ok_anom)
    check("aucune feature ne vient des étiquettes",
          not any(c.startswith(("y_", "locust_users")) or c in META_COLS for c in feature_cols))
    gaps_ok = not (flags["no_infra"] | flags["no_locust"] | flags["after_gap"])[usable].any()
    check("aucune ligne utilisable dans un trou de mesure", gaps_ok)
    locked_rows = ds["campaign_id"].str.startswith(TEST_ONLY_PREFIXES)
    check("VERROU : toutes les lignes des campagnes test final sont en test_externe",
          (ds.loc[locked_rows, "split"] == EXTERNAL_SPLIT).all(), f"{int(locked_rows.sum())} ligne(s)")
    check("VERROU : test_externe ne contient que des campagnes test final",
          locked_rows[ds["split"] == EXTERNAL_SPLIT].all())
    locked_inc = [i for i, c in zip(inc["incident_id"], inc["campaign_id"]) if c.startswith(TEST_ONLY_PREFIXES)]
    check("VERROU : aucun incident test final en train/val/test",
          all(split_of.get(i, EXTERNAL_SPLIT) == EXTERNAL_SPLIT for i in locked_inc), f"{len(locked_inc)} incident(s)")
    bad_checks = [c for c in checks if not c["ok"]]

    # ---- 6. comptages
    inc_out = inc[["incident_id", "campaign_id", "type", "service", "parameter", "start_epoch", "restore_epoch"]].copy()
    inc_out["split"] = inc_out["incident_id"].map(lambda i: split_of.get(i, ""))
    inc_out["rejet"] = inc_out["incident_id"].map(lambda i: reasons[i] or "")
    exc_rows = []
    for why in sorted(set(excl[~usable])):
        m = excl == why
        for a, b in runs(m, epochs):
            exc_rows.append({"raison": why, "debut_epoch": a, "fin_epoch": b, "secondes": b - a + STEP})
    exc_out = pd.DataFrame(exc_rows)
    excl_summary = {w: int((excl == w).sum()) * STEP for w in sorted(set(excl[~usable]))}
    table = (ds.assign(n=1).groupby(["split", "y_type"]).size().unstack(fill_value=0))
    inc_table = (inc_out[inc_out["split"] != ""].groupby(["type", "split"]).size().unstack(fill_value=0))
    warnings = []
    for typ, row in inc_table.iterrows():
        for sp in ("train", "val", "test"):
            if row.get(sp, 0) == 0:
                warnings.append(f"type {typ}: aucun incident en {sp}")
    seg_len = ds.groupby("segment_id").size() * STEP
    all_nan_train = [c for c in feature_cols
                     if ds.loc[ds["split"] == "train", c].isna().all()]

    # ---- affichage
    log(f"Exports : {', '.join(n for n, _ in metas)}")
    log(f"Lignes brutes : {n}  |  utilisables : {int(usable.sum())}  ({usable.sum() * STEP / 3600:.1f} h)")
    log("\nSecondes exclues par raison :")
    for w, s in excl_summary.items():
        log(f"  {w:55s} {s:>8d} s")
    log("\nIncidents (valides par type et split) :")
    log(inc_table.to_string())
    rej = inc_out[inc_out["rejet"] != ""]
    log(f"\nIncidents rejetés : {len(rej)}")
    if len(rej):
        log(rej.groupby(["type", "rejet"]).size().to_string())
    log("\nLignes par split et type :")
    log(table.to_string())
    log(f"\nSegments : {len(seg_len)}  durée médiane {int(seg_len.median())} s, min {int(seg_len.min())} s, max {int(seg_len.max())} s")
    log("  -> les fenêtres de l'entraînement doivent rester dans un segment")
    log(f"Features : {len(feature_cols)}  (toutes en NaN dans le train : {len(all_nan_train)})")
    for w in warnings:
        log(f"ATTENTION : {w}")
    log("\nContrôles d'intégrité :")
    for c in checks:
        log(f"  [{'OK' if c['ok'] else 'ECHEC'}] {c['controle']} {c['detail']}")
    if bad_checks:
        sys.exit("Contrôle(s) d'intégrité en échec : rien n'est écrit.")

    mapping = {}
    if args.short_names:
        mapping = {c: short_name(c) for c in feature_cols}
        new = list(mapping.values())
        if len(set(new)) != len(new) or set(new) & set(META_COLS + LABEL_COLS):
            sys.exit("Noms courts en double ou en conflit avec méta/étiquettes : rien n'est écrit.")
        ds = ds.rename(columns=mapping)
        all_nan_train = [mapping[c] for c in all_nan_train]
        feature_cols = new
        log(f"\nNoms courts : {len(mapping)} features renommées (valeurs inchangées).")

    manifest = {
        "name": args.name,
        "parametres": {"marge_apres_incident_s": args.margin, "apres_trou_s": AFTER_GAP_S, "pas_s": STEP,
                       "seed": args.seed, "fraction_val_et_test_par_type": args.holdout_fraction,
                       "types_sans_signal_exclus": [] if args.include_no_signal_types else sorted(NO_SIGNAL_TYPES)},
        "sources": [n for n, _ in metas], "labels": args.labels,
        "campagnes_test_final": sorted(c for c in camps if c.startswith(TEST_ONLY_PREFIXES)),
        "colonnes": {"meta": META_COLS, "labels": LABEL_COLS, "features": feature_cols},
        "correspondance_noms": mapping or None,   # ancien nom -> nouveau nom (voir aussi .columns.csv)
        "colonne_retiree": {"locust_users_target": "dérivée des étiquettes pour les spikes + simple consigne"},
        "lignes_utilisables": int(usable.sum()), "secondes_exclues": excl_summary,
        "incidents_par_type_et_split": {t: {k: int(v) for k, v in r.items()} for t, r in inc_table.iterrows()},
        "incidents_rejetes": rej[["incident_id", "type", "service", "rejet"]].to_dict("records"),
        "lignes_par_split_et_type": {s: {k: int(v) for k, v in r.items()} for s, r in table.iterrows()},
        "segments": {"nombre": int(len(seg_len)), "duree_mediane_s": int(seg_len.median()),
                     "duree_min_s": int(seg_len.min()), "duree_max_s": int(seg_len.max())},
        "features_toutes_nan_dans_train": all_nan_train,
        "controles": checks, "avertissements": warnings,
        "regles": [
            "Entraîner/ajuster seuils et normalisation sur train ; choisir hyperparamètres/seuil sur val ; test = une seule fois à la fin.",
            "test_externe = session jamais vue : une seule évaluation, aucun choix (seuil, paramètres, features) d'après elle.",
            "Fenêtres glissantes : uniquement vers le passé et dans un même segment_id.",
            "Aucune imputation dans ce fichier. NaN d'un service arrêté (stop) = signal ; " + ("err_* vide != 0." if args.short_names else "locust_errors_per_s vide != 0.") + "",
            "Ne jamais utiliser y_*, campaign_id, split, segment_id, epoch, timestamp comme features.",
        ],
    }
    if args.dry_run:
        log("\n[dry-run] rien n'a été écrit.")
        return
    out.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(targets["data"], index=False)
    targets["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    inc_out.to_csv(targets["incidents"], index=False)
    exc_out.to_csv(targets["excluded"], index=False)
    if args.short_names:
        pd.DataFrame({"ancien_nom": list(mapping), "nouveau_nom": list(mapping.values())}).to_csv(
            targets["columns"], index=False)
    log("\nÉcrit :")
    for p in targets.values():
        log(f"  {p}")


if __name__ == "__main__":
    main()
