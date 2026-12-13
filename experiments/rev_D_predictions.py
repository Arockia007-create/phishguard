#!/usr/bin/env python3
"""Raw predictions for every seed (path-neutral configuration T1), worked examples and seed-42 figure data.
Writes results/predictions/T1_seed<seed>.csv.gz (split, url, registered domain, label, p_CatBoost, p_XGBoost) and
results/rev_D.json (worked examples, SHAP ranking of the deployed CatBoost model on the full seed-42 test set,
reliability diagram and band composition)."""
import gzip, csv, random
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_common import pg, H
from catboost import Pool

ROOT = Path(__file__).resolve().parents[1]
PD = ROOT / "results" / "predictions"; PD.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "results" / "rev_D.json"
R = {}
S = load_external()
for seed in SEEDS:
    data = t1_items(seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
    X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed)
    cat, xg = fit_pair(X[tr], y[tr], X[va], y[va], seed)
    pc, px = cat.predict_proba(X)[:, 1], xg.predict_proba(X)[:, 1]
    split = np.empty(len(y), dtype=object); split[tr] = "train"; split[va] = "validation"; split[te] = "test"
    with gzip.open(PD / f"T1_seed{seed}.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh); w.writerow(["split", "url", "registered_domain", "label", "p_catboost", "p_xgboost"])
        for i in range(len(y)):
            w.writerow([split[i], items[i][0], items[i][1], int(y[i]), f"{pc[i]:.6f}", f"{px[i]:.6f}"])
    # external sets: identical sampling to rev_A.py (same generator seeds and order)
    train_dom = set(groups[tr]) | set(groups[va]); rng = random.Random(1000 + seed)
    ext = lambda u, n: capped(u, rng, n, exclude=train_dom)
    sets = [("OpenPhish (phish)", ext(S["op_feed"], 1000), 1), ("Sahingoz phishing (phish)", ext(S["pdd_phish"], 3000), 1),
            ("Sahingoz legitimate, real paths", ext(S["pdd_legit"], 3000), 0), ("FZ-benign, real paths", ext(S["fz_good"], 3000), 0),
            ("CrUX popular, origin", ext(S["crux_pop"], 1000), 0), ("CrUX long tail, origin", ext(S["crux_tail"], 3000), 0)]
    with gzip.open(PD / f"T1_seed{seed}_external.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh); w.writerow(["set", "url", "registered_domain", "label", "p_catboost", "p_xgboost"])
        for nm, its, lab in sets:
            if not its: continue
            Z = np.stack([it[2] for it in its]); a, b = cat.predict_proba(Z)[:, 1], xg.predict_proba(Z)[:, 1]
            for it, p1, p2 in zip(its, a, b):
                w.writerow([nm, it[0], it[1], lab, f"{p1:.6f}", f"{p2:.6f}"])
    print("seed", seed, flush=True)
    if seed != 42:
        continue
    # SHAP ranking of the deployed model (CatBoost) on the full seed-42 test set
    sh = cat.get_feature_importance(Pool(X[te]), type="ShapValues")[:, :-1]
    imp = np.abs(sh).mean(0)
    R["shap_catboost_full_test"] = {"n": int(len(te)), "ranking": sorted(zip(H, imp.tolist()), key=lambda t: -t[1])}
    # reliability of the deployed model
    p = pc[te]; yy = y[te]; bins = np.linspace(0, 1, 11); rel = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any(): rel.append({"mean_p": float(p[m].mean()), "frac": float(yy[m].mean()), "n": int(m.sum())})
    R["reliability_catboost"] = rel; R["ece_catboost"] = ece(yy, p)
    trusted = set(groups[tr][y[tr] == 0]) | set(pg.BRAND_DOMAINS)
    ex = []
    for u in ["https://www.google.com/", "http://paypa1-secure-login.xyz/verify/account", "https://karunya-login.com/",
              "http://secure.paypal.com.account-verify.top/signin", "https://xk3j9qwz7.weebly.com/a/b"]:
        it = parse_one(u); pp = float(cat.predict_proba(it[2][None])[:, 1][0])
        sig = pg.typo_signals(it[3], it[4]) + ([{"points": 6, "text": "free hosting platform"}] if it[5]["hosting_platform"] else []) + ([{"points": 8, "text": "link shortener"}] if it[5]["shortener"] else [])
        tr_ = it[1] in pg.BRAND_DOMAINS and not it[5]["hosting_platform"]   # released service: brand domains only
        Rv, kap = pg.combine_score(pp, [s["points"] for s in sig], tr_, False)
        s1 = cat.get_feature_importance(Pool(it[2][None]), type="ShapValues")[0, :-1]
        top = [(H[j], float(s1[j])) for j in np.argsort(-s1)[:4] if s1[j] > 0.25]
        ex.append({"url": u, "p": pp, "evidence": sum(s["points"] for s in sig), "signals": [s["text"] for s in sig], "trusted": tr_, "kappa": kap, "R": Rv, "top_shap": top})
    R["worked_examples"] = ex
save(R, OUT)
print("done")
