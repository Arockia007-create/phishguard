#!/usr/bin/env python3
"""Offline decision layer for the RELEASED configuration: CatBoost probability, trusted list = brand domains only.
Per-item ablation and sensitivity (Table 13) from the raw per-seed predictions of rev_D_predictions.py, plus the
earlier trusted list (all legitimate training domains) for comparison, and the worked examples (seed 42)."""
import csv, gzip, random
import numpy as np
from rev_common import *                                     # noqa
from rev_common import pg, H
from catboost import Pool

ROOT = Path(__file__).resolve().parents[1]; PD = ROOT / "results" / "predictions"; OUT = ROOT / "results" / "rev_F.json"
W0 = {"homoglyph": 30, "close_typo": 28, "brand_in_sub": 28, "brand_in_label": 18, "same_label_other_tld": 10, "brand_in_path": 8, "hosting": 6, "shortener": 8}
def items_of(it):
    u, reg, x, p, t, f = it; k = []
    if not t["is_brand"]:
        for name in ("homoglyph", "close_typo", "brand_in_sub", "brand_in_label", "same_label_other_tld"):
            if t[name]: k.append(name); break
        if t["brand_in_path"] and not t["brand_in_sub"] and not t["brand_in_label"]: k.append("brand_in_path")
    if f["hosting_platform"]: k.append("hosting")
    if f["shortener"]: k.append("shortener")
    return k
def eq(pb, K, T, W=W0, cap=55, kt=0.35, override=25, drop=(), no_trust=False):
    out = np.empty(len(pb))
    for i, (p_, ks, tr) in enumerate(zip(pb, K, T)):
        ev = min(sum(W[k] for k in ks if k not in drop), cap); kap = kt if (tr and not no_trust and ev < override) else 1.0
        out[i] = max(0.0, min(100.0, kap * (100 * p_ + ev)))
    return out / 100
def sc(y, s): return {"auc": float(roc_auc_score(y, s)), "tpr_hi": float((s > .6)[y == 1].mean()), "fpr_hi": float((s > .6)[y == 0].mean())}

R = {"runs": {}}
for seed in SEEDS:
    rows = list(csv.DictReader(gzip.open(PD / f"T1_seed{seed}.csv.gz", "rt"))); ext = list(csv.DictReader(gzip.open(PD / f"T1_seed{seed}_external.csv.gz", "rt")))
    train_legit = {r["registered_domain"] for r in rows if r["split"] in ("train", "validation") and r["label"] == "0"}
    run = {}
    for nm, rr in (("in-distribution", [r for r in rows if r["split"] == "test"]), ("pooled external", ext)):
        its = [parse_one(r["url"]) for r in rr]; keep = [i for i, it in enumerate(its) if it is not None]
        its = [its[i] for i in keep]; y = np.array([int(rr[i]["label"]) for i in keep]); p = np.array([float(rr[i]["p_catboost"]) for i in keep])
        K = [items_of(it) for it in its]
        Tb = np.array([it[1] in pg.BRAND_DOMAINS and not it[5]["hosting_platform"] for it in its])
        To = np.array([(it[1] in pg.BRAND_DOMAINS or it[1] in train_legit) and not it[5]["hosting_platform"] for it in its])
        d = {"model only": sc(y, p), "full": sc(y, eq(p, K, Tb)), "full, earlier trusted list": sc(y, eq(p, K, To)),
             "trusted_share": {"brand": [float(Tb[y == 1].mean()), float(Tb[y == 0].mean())], "earlier": [float(To[y == 1].mean()), float(To[y == 0].mean())]}}
        for k in W0: d[f"drop {k}"] = sc(y, eq(p, K, Tb, drop=(k,)))
        d["drop trusted discount"] = sc(y, eq(p, K, Tb, no_trust=True))
        for s_ in (0.5, 2.0): d[f"weights x{s_}"] = sc(y, eq(p, K, Tb, W={k: v * s_ for k, v in W0.items()}))
        for c_ in (35, 1000): d[f"cap {c_}"] = sc(y, eq(p, K, Tb, cap=c_))
        for k_ in (0.2, 0.75): d[f"kappa_T {k_}"] = sc(y, eq(p, K, Tb, kt=k_))
        run[nm] = d
    R["runs"][str(seed)] = run; print("seed", seed, flush=True)
# worked examples: seed-42 CatBoost, released configuration
data = t1_items(42); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, 42)
cat = new_cat(42).fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
ex = []
for u in ["https://www.google.com/", "http://paypa1-secure-login.xyz/verify/account", "https://microsoft-account-verify.com/",
          "http://secure.paypal.com.account-verify.top/signin", "https://xk3j9qwz7.weebly.com/a/b"]:
    it = parse_one(u); pp = float(cat.predict_proba(it[2][None])[:, 1][0])
    sig = pg.typo_signals(it[3], it[4]) + ([{"points": 6, "text": "free hosting platform"}] if it[5]["hosting_platform"] else []) + ([{"points": 8, "text": "link shortener"}] if it[5]["shortener"] else [])
    trd = it[1] in pg.BRAND_DOMAINS and not it[5]["hosting_platform"]
    Rv, kap = pg.combine_score(pp, [s["points"] for s in sig], trd, False)
    s1 = cat.get_feature_importance(Pool(it[2][None]), type="ShapValues")[0, :-1]
    ex.append({"url": u, "p": pp, "evidence": sum(s["points"] for s in sig), "signals": [s["text"] for s in sig], "trusted": trd, "kappa": kap, "R": Rv,
               "top_shap": [(H[j], float(s1[j])) for j in np.argsort(-s1)[:4] if s1[j] > 0.25]})
R["worked_examples"] = ex
save(R, OUT); print("done")
