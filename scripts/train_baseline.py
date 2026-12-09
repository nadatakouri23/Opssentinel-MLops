#!/usr/bin/env python3
"""Baseline de détection d'anomalies sur dataset_v2, avec les conclusions de l'EDA.

Ce que fait le script
  1. Calcule des features CAUSALES (passé seulement), segment par segment (jamais à cheval sur deux) :
       - variation relative de chaque mesure par rapport à la médiane des 60 s précédentes (dev_*)
       - pente sur les 30 dernières secondes, relative, en %/min (slope_*)
       - pour CPU et réseau : variation de la valeur PAR REQUÊTE (adj_*), qui retire l'effet de la charge
       - la charge elle-même (dev_load, slope_load, à partir de rps_product)
       - taux d'erreurs par requête (err_ratio) : une série absente compte 0 erreur ; AUCUN indicateur "absent"
       - down_<service> : 1 si les mesures du service sont absentes (service arrêté), signal réel et propre à l'infra
     Aucun niveau absolu : la mémoire de db (27 Mo ou 108 Mo selon la campagne) ne peut plus identifier la campagne.
  2. Supprime les doublons : réseau émis (= réseau reçu), pages rps (= la charge), puis toute feature corrélée
     à plus de 0,95 avec une feature déjà gardée (corrélations calculées sur le train).
  3. Entraîne 4 modèles : référence "latence seule", IsolationForest (train normal seulement),
     régression logistique et Random Forest (train, classes équilibrées).
  4. Choisit hyperparamètres et seuil sur VAL. Le TEST n'est évalué qu'avec --final, une seule fois.
  5. Évalue par ligne, par type d'incident et par incident (détecté ? délai ? fausses alarmes par heure).
  6. Mesure ce qui reste de l'effet de campagne (voir "diagnostic de campagne").
  7. Suit tout dans MLflow (base locale mlruns/, ignorée par git).
  8. EXAMEN FINAL (--final --external) : les mêmes modèles et seuils sur la session `test_externe` de dataset_v3,
     une seule fois (le résultat est écrit dans docs/examen_final.json, qui bloque tout nouveau passage).

Exemples :
    python scripts/train_baseline.py --no-mlflow          # développement : val seulement
    python scripts/train_baseline.py --final              # run officiel : val + test, tout dans MLflow
    python scripts/train_baseline.py --final --external   # examen final sur la session jamais vue (une fois)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

STEP = 5
BASE_ROWS = 12      # médiane des 60 s précédentes
HIST_MIN = 6        # au moins 30 s d'historique dans le segment pour calculer une ligne
SLOPE_ROWS = 7      # pente sur 30 s
K_ALARM = 3         # une alarme = au moins 3 lignes consécutives (15 s) au-dessus du seuil
CORR_MAX = 0.95
SERVICES = ["webui", "auth", "image", "persistence", "recommender", "db", "registry"]
PAGES = ["home", "login_page", "login", "logout", "profile", "category", "product", "cart_add", "checkout"]
TYPES = ["cpu", "pause", "stop", "spike", "memory_leak"]
LOAD = "rps_product"
DATA = "data/processed/dataset_v2.parquet"
MANIFEST = "data/processed/dataset_v2.manifest.json"
DATA_SHA = "46ea9b046008da80"                          # dataset sur lequel les modèles sont appris
EXTERNAL_DATA = "data/processed/dataset_v3.parquet"     # seul le split test_externe en est lu
EXTERNAL_REPORT = "docs/examen_final.json"


def log(msg=""):
    print(msg, flush=True)


# ------------------------------------------------------------------ features
def _base(g):
    return g.shift(1).rolling(BASE_ROWS, min_periods=HIST_MIN).median()


def _dev(g):
    return g / _base(g).replace(0, np.nan) - 1


_K = np.arange(SLOPE_ROWS) - (SLOPE_ROWS - 1) / 2
_DEN = (_K ** 2).sum()


def _slope(g):
    raw = g.rolling(SLOPE_ROWS, min_periods=SLOPE_ROWS).apply(lambda w: (_K * w).sum() / _DEN, raw=True)
    return raw / _base(g).replace(0, np.nan) * 12          # relatif, par minute (12 lignes = 1 min)


def build_features(df: pd.DataFrame):
    """Features causales par segment. N'utilise que des colonnes de mesures (jamais y_*, campagne, split)."""
    parts, seg = [], df["segment_id"].values
    cpu = [f"cpu_{s}" for s in SERVICES]; mem = [f"mem_{s}" for s in SERVICES]; net = [f"net_in_{s}" for s in SERVICES]
    lat50 = [f"lat50_{p}" for p in PAGES]; lat95 = [f"lat95_{p}" for p in PAGES]
    rps = [f"rps_{p}" for p in PAGES]; err = [f"err_{p}" for p in PAGES]
    for sid, g in df.groupby("segment_id", sort=False):
        out = {}
        load = g[LOAD].replace(0, np.nan)
        d = _dev(g[cpu + mem + net + lat50 + lat95 + [LOAD]])
        sl = _slope(g[cpu + mem + net + [LOAD]])
        for c in cpu + mem + net:
            out[f"dev_{c}"] = d[c]; out[f"slope_{c}"] = sl[c]
        for c in cpu + net:                                    # variation par requête (charge retirée)
            out[f"adj_{c}"] = _dev(g[[c]].div(load, axis=0))[c]
        out["dev_load"] = d[LOAD]; out["slope_load"] = sl[LOAD]
        for c in lat50 + lat95:
            out[f"dev_{c}"] = d[c]
        tot = g[rps].sum(axis=1).replace(0, np.nan)
        er = (g[err].fillna(0).sum(axis=1) / tot).fillna(0)    # série absente = aucune erreur vue = 0
        out["err_ratio"] = er; out["err_ratio_30s"] = er.rolling(SLOPE_ROWS, min_periods=1).mean()
        for s in SERVICES:
            out[f"down_{s}"] = (g[f"cpu_{s}"].isna() | g[f"mem_{s}"].isna() | g[f"net_in_{s}"].isna()).astype(float)
        o = pd.DataFrame(out, index=g.index)
        o["_hist"] = np.arange(len(g))
        parts.append(o)
    X = pd.concat(parts).loc[df.index]
    hist = X.pop("_hist")
    for c in X.columns:
        if not c.startswith(("down_", "err_")):
            X[c] = X[c].clip(-10, 10)                          # évite qu'une base minuscule fasse exploser une valeur
    X = X.fillna(0.0)                                          # aucune variation observable = 0
    return X, (hist >= HIST_MIN).values


def priority_order(cols):
    """Les signaux indépendants de la charge d'abord : ils survivent au filtre de corrélation."""
    def key(c):
        for i, p in enumerate(["dev_load", "slope_load", "err_", "down_", "dev_mem_", "slope_mem_", "dev_lat95_",
                               "dev_lat50_", "adj_cpu_", "adj_net_in_", "dev_cpu_", "slope_cpu_",
                               "dev_net_in_", "slope_net_in_"]):
            if c.startswith(p):
                return i, cols.index(c)
        return 99, cols.index(c)
    return sorted(cols, key=key)


def dedupe(Xtr: pd.DataFrame, order):
    corr = Xtr.corr().abs()
    kept, dropped = [], {}
    for c in order:
        if Xtr[c].std() == 0:
            dropped[c] = "constante dans le train"
            continue
        hit = next((k for k in kept if corr.loc[c, k] > CORR_MAX), None)
        if hit:
            dropped[c] = f"corrélée à {hit} (r={corr.loc[c, hit]:.3f})"
        else:
            kept.append(c)
    return kept, dropped


# ------------------------------------------------------------------ évaluation
def pick_threshold(y, s):
    cand = np.unique(np.quantile(s, np.linspace(0.5, 0.999, 300)))
    best, thr = -1, cand[0]
    for t in cand:
        f = s >= t
        tp = (f & (y == 1)).sum(); fp = (f & (y == 0)).sum(); fn = (~f & (y == 1)).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best:
            best, thr = f1, t
    return float(thr)


def row_metrics(y, s, thr):
    f = s >= thr
    tp = int((f & (y == 1)).sum()); fp = int((f & (y == 0)).sum()); fn = int((~f & (y == 1)).sum())
    return {"precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "fpr": fp / max(int((y == 0).sum()), 1),
            "pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s))}


def _runs(flag):
    out, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            out.append((i, j)); i = j + 1
        else:
            i += 1
    return out


def incident_eval(sub: pd.DataFrame, flags: np.ndarray):
    """Détection par incident (>= K_ALARM lignes consécutives dans l'incident) et fausses alarmes en normal."""
    sub = sub.reset_index(drop=True)
    rows, fa, normal_rows = [], 0, 0
    for _, idx in sub.groupby("segment_id").indices.items():
        g, f = sub.iloc[idx], flags[idx]
        y = g["y_anomaly"].values
        for a, b in _runs(y == 0):                                 # étendues normales
            normal_rows += b - a + 1
            fa += sum(1 for i, j in _runs(f[a:b + 1]) if j - i + 1 >= K_ALARM)
        for iid, gi in g[y == 1].groupby("y_incident_id"):
            pos = np.where(g["y_incident_id"].values == iid)[0]
            r = [(i, j) for i, j in _runs(f[pos]) if j - i + 1 >= K_ALARM]
            delay = float(g["epoch"].values[pos[r[0][0]]] - g["epoch"].values[pos[0]]) if r else np.nan
            rows.append({"incident_id": iid, "type": gi["y_type"].iloc[0],
                         "service": gi["y_service"].iloc[0] if isinstance(gi["y_service"].iloc[0], str) else "(global)",
                         "campagne": gi["campaign_id"].iloc[0].split("-")[0], "lignes": len(pos),
                         "detecte": bool(r), "delai_s": delay, "part_lignes_alarmes": float(f[pos].mean())})
    return pd.DataFrame(rows), fa, normal_rows * STEP / 3600


def evaluate(name, sub, s, thr):
    """Toutes les métriques d'un modèle sur un sous-ensemble (val ou test)."""
    y = sub["y_anomaly"].values
    flags = s >= thr
    res = {"row": row_metrics(y, s, thr), "type": {}, "campagne": {}}
    for t in TYPES:
        m = (sub["y_type"] == t).values
        mn = (y == 0)
        if m.any():
            res["type"][t] = {"recall_lignes": float(flags[m].mean()),
                              "auc_vs_normal": float(roc_auc_score(np.r_[np.ones(m.sum()), np.zeros(mn.sum())],
                                                                   np.r_[s[m], s[mn]]))}
    inc, fa, hours = incident_eval(sub, flags)
    for t in TYPES:
        g = inc[inc.type == t]
        if len(g):
            res["type"][t].update({"incidents": int(len(g)), "detectes": int(g.detecte.sum()),
                                   "delai_median_s": float(g.delai_s.median()) if g.detecte.any() else np.nan})
    res["fausses_alarmes_par_heure"] = fa / hours if hours else np.nan
    res["heures_normales"] = hours
    camp = sub["campaign_id"].str.split("-").str[0].values
    for c in np.unique(camp):                                      # taux de fausses détections par campagne
        m = (camp == c) & (y == 0)
        if m.sum() >= 20:
            res["campagne"][c] = float(flags[m].mean())
    # memory_leak seulement dans sa campagne : fuite contre normal de la MÊME campagne
    mm = (camp == "memory")
    if (mm & (sub["y_type"] == "memory_leak").values).any() and (mm & (y == 0)).any():
        ym = y[mm]
        res["memory_intra"] = {"auc": float(roc_auc_score(ym, s[mm])), "recall": float(flags[mm][ym == 1].mean()),
                               "fpr": float(flags[mm][ym == 0].mean())}
    return res, inc


def campaign_probe(Xtr, Xev, camp_tr, camp_ev):
    """Peut-on retrouver la campagne mémoire à partir des features, sur des lignes NORMALES ? (1,0 = fuite totale)"""
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(sc.transform(Xtr), camp_tr == "memory")
    p = m.decision_function(sc.transform(Xev))
    return float(roc_auc_score(camp_ev == "memory", p))


# ------------------------------------------------------------------ examen final
def load_external():
    """Lignes de la session jamais vue, avec les mêmes features causales (calculées segment par segment)."""
    df = pd.read_parquet(EXTERNAL_DATA)
    df = df[df.split == "test_externe"].sort_values("epoch").reset_index(drop=True)
    if df.empty:
        sys.exit("Aucune ligne test_externe dans " + EXTERNAL_DATA)
    X, elig = build_features(df)
    return df[elig].reset_index(drop=True), X[elig].reset_index(drop=True)


def external_report(results, models, chosen, D, sha):
    clean = lambda v: None if isinstance(v, float) and np.isnan(v) else v
    out = {"campagnes": sorted(D.campaign_id.unique()), "lignes": int(len(D)), "dataset_apprentissage_sha256": sha,
           "dataset_externe_sha256": hashlib.sha256(Path(EXTERNAL_DATA).read_bytes()).hexdigest()[:16],
           "modele_choisi_sur_val_avant_examen": chosen, "modeles": {}}
    for n, r in results.items():
        e, inc = r["externe"]
        out["modeles"][n] = {
            "parametres": models[n]["params"], "seuil": models[n]["thr"], "lignes": e["row"],
            "fausses_alarmes_par_heure": e["fausses_alarmes_par_heure"], "heures_normales": e["heures_normales"],
            "par_type": {t: {k: clean(v) for k, v in x.items()} for t, x in e["type"].items()},
            "incidents": [{k: clean(v) for k, v in row.items()} for row in inc.to_dict("records")]}
    return out


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", action="store_true", help="évalue AUSSI le test (une seule fois), pour le run officiel")
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--external", action="store_true", help="examen final sur test_externe (avec --final), une seule fois")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--experiment", default="opssentinel-baseline")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    os.chdir(root)
    if args.external and not args.final:
        sys.exit("--external s'utilise avec --final.")
    if args.external and Path(EXTERNAL_REPORT).exists():
        sys.exit(f"L'examen final a déjà été passé ({EXTERNAL_REPORT}) : il ne se refait pas.")
    df = pd.read_parquet(DATA).sort_values("epoch").reset_index(drop=True)
    man = json.loads(Path(MANIFEST).read_text(encoding="utf-8"))
    raw_feats = man["colonnes"]["features"]
    sha = hashlib.sha256(Path(DATA).read_bytes()).hexdigest()[:16]
    log(f"dataset_v2 : {len(df)} lignes, {len(raw_feats)} features brutes (sha256 {sha})")
    if sha != DATA_SHA:
        sys.exit(f"dataset_v2 a changé (attendu {DATA_SHA}).")

    X_all, elig = build_features(df)
    assert not any(c.startswith(("y_", "split", "campaign", "segment", "epoch", "timestamp")) for c in X_all.columns)
    log(f"Features construites : {X_all.shape[1]} ; lignes avec >= 30 s d'historique dans leur segment : "
        f"{int(elig.sum())} / {len(df)}")
    D = df[elig].reset_index(drop=True); X = X_all[elig].reset_index(drop=True)
    tr, va, te = (D.split == "train").values, (D.split == "val").values, (D.split == "test").values
    log(f"Lignes utilisées : train {tr.sum()}  val {va.sum()}  test {te.sum()} (test non évalué sans --final)")

    kept, dropped = dedupe(X[tr], priority_order(list(X.columns)))
    log(f"Après suppression des doublons : {len(kept)} features gardées, {len(dropped)} retirées")
    for c, why in dropped.items():
        log(f"   retirée {c:32s} {why}")
    Xk = X[kept]

    # référence naïve : la pire latence p95 parmi les pages (aucun apprentissage)
    naive = X[[f"dev_lat95_{p}" for p in PAGES]].max(axis=1).values

    scaler = StandardScaler().fit(Xk[tr])
    Z = scaler.transform(Xk)
    ytr = D.y_anomaly.values
    models = {}
    models["reference_latence"] = {"score": naive, "params": {"regle": "max des dev_lat95 sur les 9 pages"}}
    iforest = IsolationForest(n_estimators=300, random_state=args.seed).fit(Xk[tr & (ytr == 0)])
    models["isolation_forest"] = {"score": -iforest.score_samples(Xk), "params": {"n_estimators": 300, "fit": "train normal seulement"},
                                  "model": iforest}
    best = None
    for C in [0.01, 0.1, 1.0, 10.0]:
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=args.seed).fit(Z[tr], ytr[tr])
        sc_ = lr.decision_function(Z)
        ap_ = average_precision_score(ytr[va], sc_[va])
        log(f"   logistique C={C:<5} PR-AUC val = {ap_:.3f}")
        if best is None or ap_ > best[0]:
            best = (ap_, C, lr, sc_)
    models["regression_logistique"] = {"score": best[3], "params": {"C": best[1], "class_weight": "balanced"}, "model": best[2]}

    best = None
    for leaf in [1, 5, 20]:
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=leaf, class_weight="balanced_subsample",
                                    random_state=args.seed, n_jobs=-1).fit(Xk[tr], ytr[tr])
        sc_ = rf.predict_proba(Xk)[:, 1]
        ap_ = average_precision_score(ytr[va], sc_[va])
        log(f"   forêt min_samples_leaf={leaf:<3} PR-AUC val = {ap_:.3f}")
        if best is None or ap_ > best[0]:
            best = (ap_, leaf, rf, sc_)
    models["random_forest"] = {"score": best[3], "model": best[2],
                               "params": {"n_estimators": 300, "min_samples_leaf": best[1], "class_weight": "balanced_subsample"}}

    # seuil choisi sur val (jamais sur test)
    results = {}
    for name, m in models.items():
        s = m["score"]
        m["thr"] = pick_threshold(ytr[va], s[va])
        results[name] = {"val": evaluate(name, D[va], s[va], m["thr"])}
        if args.final:
            results[name]["test"] = evaluate(name, D[te], s[te], m["thr"])

    # modèle retenu : choisi sur val, AVANT de regarder l'examen final
    chosen = max(results, key=lambda n: results[n]["val"][0]["row"]["pr_auc"])
    log(f"Modèle retenu d'après val (PR-AUC) : {chosen}")

    if args.external:
        De, Xe = load_external()
        Xek = Xe[kept]
        scores = {"reference_latence": Xe[[f"dev_lat95_{p}" for p in PAGES]].max(axis=1).values,
                  "isolation_forest": -models["isolation_forest"]["model"].score_samples(Xek),
                  "regression_logistique": models["regression_logistique"]["model"].decision_function(scaler.transform(Xek)),
                  "random_forest": models["random_forest"]["model"].predict_proba(Xek)[:, 1]}
        for name in models:
            results[name]["externe"] = evaluate(name, De, scores[name], models[name]["thr"])
        Path(EXTERNAL_REPORT).write_text(
            json.dumps(external_report(results, models, chosen, De, sha), ensure_ascii=False, indent=2), encoding="utf-8")

    # diagnostic de campagne : normaux seulement
    camp = D.campaign_id.str.split("-").str[0].values
    norm = (ytr == 0)
    ev = (va | te) if args.final else va
    raw_levels = df.loc[elig].reset_index(drop=True)[[f"cpu_{s}" for s in SERVICES] + [f"mem_{s}" for s in SERVICES] +
                                                    [f"net_in_{s}" for s in SERVICES] + [LOAD]].fillna(0)
    probe = {"niveaux_bruts": campaign_probe(raw_levels[tr & norm], raw_levels[ev & norm], camp[tr & norm], camp[ev & norm]),
             "features_gardees": campaign_probe(Xk[tr & norm], Xk[ev & norm], camp[tr & norm], camp[ev & norm])}

    # ------------------------------------------------ affichage
    def show(split):
        log(f"\n=== {split.upper()} ===")
        head = f"{'modèle':24s} {'PR-AUC':>7s} {'ROC':>6s} {'préc.':>6s} {'rappel':>7s} {'F1':>6s} {'FPR':>6s} {'fausses al./h':>14s}"
        log(head)
        for n, r in results.items():
            e = r[split][0]; m = e["row"]
            log(f"{n:24s} {m['pr_auc']:7.3f} {m['roc_auc']:6.3f} {m['precision']:6.3f} {m['recall']:7.3f} {m['f1']:6.3f} "
                f"{m['fpr']:6.3f} {e['fausses_alarmes_par_heure']:14.1f}")
        log(f"\nPar type (rappel lignes | AUC type-vs-normal | incidents détectés | délai médian s) :")
        for t in TYPES:
            cells = []
            for n, r in results.items():
                x = r[split][0]["type"].get(t)
                cells.append("-" if not x else f"{x['recall_lignes']:.2f} | {x['auc_vs_normal']:.2f} | {x['detectes']}/{x['incidents']} | {x['delai_median_s']:.0f}")
            log(f"  {t:12s} " + "   ".join(f"{n[:6]}: {c}" for n, c in zip(results, cells)))
        log("Fausses détections par campagne (part des lignes normales en alarme) :")
        for n, r in results.items():
            log(f"  {n:24s} {({k: round(v, 3) for k, v in r[split][0]['campagne'].items()})}   memory intra-campagne : "
                f"{({k: round(v, 3) for k, v in r[split][0].get('memory_intra', {}).items()})}")
    show("val")
    if args.final:
        show("test")
    if args.external:
        show("externe")
    log(f"\nDiagnostic de campagne (AUC pour retrouver la campagne mémoire sur des lignes NORMALES ; 0,5 = impossible) : "
        f"niveaux bruts {probe['niveaux_bruts']:.3f}  |  features gardées {probe['features_gardees']:.3f}")
    if hasattr(models["regression_logistique"]["model"], "coef_"):
        coef = pd.Series(models["regression_logistique"]["model"].coef_[0], index=kept)
        log("\nRégression logistique, 12 coefficients les plus forts (features standardisées) :")
        log(coef.reindex(coef.abs().sort_values(ascending=False).index).head(12).round(3).to_string())

    # ------------------------------------------------ MLflow + figure
    if args.final:
        make_figure(results)
    if args.external:
        make_figure(results, "externe", "docs/figures/fig09_examen_final.png")
    if args.no_mlflow:
        return
    import mlflow
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlruns/mlflow.db")
    mlflow.set_experiment(args.experiment)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    split_names = ["val"] + (["test"] if args.final else []) + (["externe"] if args.external else [])
    for name, m in models.items():
        with mlflow.start_run(run_name=name + ("" if args.final else "_dev")):
            mlflow.set_tags({"dataset": "dataset_v2", "dataset_sha256": sha, "git_commit": commit,
                             "test_evalue": str(args.final), "examen_final": str(args.external),
                             "modele_retenu_val": str(name == chosen), "etape": "baseline"})
            mlflow.log_params({**{k: str(v) for k, v in m["params"].items()}, "n_features": len(kept),
                               "n_features_avant_dedoublonnage": X.shape[1], "base_s": BASE_ROWS * STEP,
                               "pente_s": SLOPE_ROWS * STEP, "alarme_k_lignes": K_ALARM, "corr_max": CORR_MAX,
                               "seed": args.seed, "seuil": round(m["thr"], 6)})
            for sp in split_names:
                e, inc = results[name][sp]
                for k, v in e["row"].items():
                    mlflow.log_metric(f"{sp}_{k}", v)
                mlflow.log_metric(f"{sp}_fausses_alarmes_par_heure", e["fausses_alarmes_par_heure"])
                for t, x in e["type"].items():
                    for k, v in x.items():
                        if not (isinstance(v, float) and np.isnan(v)):
                            mlflow.log_metric(f"{sp}_{t}_{k}", v)
                for c, v in e["campagne"].items():
                    mlflow.log_metric(f"{sp}_fpr_campagne_{c}", v)
                for k, v in e.get("memory_intra", {}).items():
                    mlflow.log_metric(f"{sp}_memory_intra_{k}", v)
                inc.to_csv(f"mlruns/_tmp_incidents_{sp}.csv", index=False)
                mlflow.log_artifact(f"mlruns/_tmp_incidents_{sp}.csv", artifact_path="incidents")
            mlflow.log_metric("diagnostic_campagne_auc_niveaux_bruts", probe["niveaux_bruts"])
            mlflow.log_metric("diagnostic_campagne_auc_features_gardees", probe["features_gardees"])
            mlflow.log_dict({"gardees": kept, "retirees": dropped}, "features.json")
            if name != "reference_latence":
                import mlflow.sklearn
                mlflow.sklearn.log_model(m["model"], name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])
            if args.final and Path("docs/figures/fig08_baseline_par_type.png").exists():
                mlflow.log_artifact("docs/figures/fig08_baseline_par_type.png")
            if args.external:
                mlflow.log_artifact("docs/figures/fig09_examen_final.png")
                mlflow.log_artifact(EXTERNAL_REPORT)
    for p in Path("mlruns").glob("_tmp_incidents_*.csv"):
        p.unlink()
    log("\nMLflow : mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   (puis http://localhost:5000)")


def make_figure(results, split="test", path="docs/figures/fig08_baseline_par_type.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results)
    cols = {"reference_latence": "#9aa5b1", "isolation_forest": "#e07b39", "regression_logistique": "#2471a3",
            "random_forest": "#2e8b57"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    w = 0.8 / len(names)
    off = (np.arange(len(names)) - (len(names) - 1) / 2) * w
    label = "test" if split == "test" else "session jamais vue"
    for i, n in enumerate(names):
        e = results[n][split][0]
        ax[0].bar(np.arange(5) + off[i], [e["type"].get(t, {}).get("recall_lignes", 0) for t in TYPES], w, color=cols[n], label=n)
        ax[1].bar(np.arange(5) + off[i], [e["type"].get(t, {}).get("detectes", 0) / max(e["type"].get(t, {}).get("incidents", 1), 1)
                                          for t in TYPES], w, color=cols[n])
    for a, t in zip(ax[:2], [f"Part des lignes d'incident en alarme ({label})", f"Part des incidents détectés ({label})"]):
        a.set_xticks(range(5)); a.set_xticklabels(TYPES); a.set_ylim(0, 1.05); a.set_title(t); a.grid(alpha=.25)
    ax[0].legend(fontsize=8)
    for i, n in enumerate(names):
        ax[2].bar(i, results[n][split][0]["fausses_alarmes_par_heure"], color=cols[n])
    ax[2].set_xticks(range(len(names))); ax[2].set_xticklabels([n[:12] for n in names], fontsize=8)
    ax[2].set_title(f"Fausses alarmes par heure de normal ({label})"); ax[2].grid(alpha=.25)
    plt.tight_layout(); Path("docs/figures").mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":
    main()
