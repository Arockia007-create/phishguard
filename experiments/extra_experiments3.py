#!/usr/bin/env python3
"""Explanation stability and offline decision-layer evaluation for the journal manuscript.
(1) Global TreeSHAP importance per seed -> rank stability across seeds; per-URL agreement of CatBoost and XGBoost explanations.
(2) The full offline risk score R of Eq. (1) (model probability + rule evidence available without network access:
    brand/typo signals, shared hosting, link shorteners; trusted-domain discount) evaluated on the domain-grouped test sets.
Run next to phishguard.py:  python extra_experiments3.py  -> results_extra3.json"""
import json, time
import numpy as np
import phishguard as pg
pg.synth_legit_domain = lambda rng: "google.com"
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupShuffleSplit
from catboost import CatBoostClassifier, Pool
from xgboost import XGBClassifier
import xgboost as xgb_lib

SEEDS = list(range(42, 52))   # ten seeds
H = pg.FEATURES
GROUPS = {"Length and counts": ["url_len", "host_len", "path_len", "query_len", "n_dots_host", "n_hyphens_host", "n_digits_host", "n_digits_url", "n_at", "n_slashes", "n_qmarks", "n_equals", "n_amps", "n_percent", "n_underscores", "double_slash_path"],
          "Host structure": ["n_subdomains", "has_ip", "has_port", "punycode", "tld_abused", "tld_len", "shortener", "hosting_platform"],
          "Randomness and ratios": ["host_entropy", "path_entropy", "digit_ratio", "special_ratio"],
          "Keywords and tokens": ["kw_host", "kw_path", "longest_host_token", "avg_host_token"],
          "Path and file type": ["n_path_segments", "path_script_ext", "path_risky_ext"],
          "Typo-squatting and brand": list(pg.TYPO_FEATURES)}
assert sum(len(v) for v in GROUPS.values()) == len(H), sum(len(v) for v in GROUPS.values())

def split(groups, y, seed):
    idx = np.arange(len(y))
    tr, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=seed).split(idx, y, groups))
    t2, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(tr, y[tr], groups[tr]))
    return tr[t2], tr[va], te

R = {"seeds": SEEDS, "runs": {}}
t0 = time.time()
for seed in SEEDS:
    print("seed", seed, flush=True)
    df = pg.build_dataset(per_class=10000, seed=seed)
    urls, y_all = df.url.tolist(), df.label.values
    X, groups, keep, P, T, F = [], [], [], [], [], []
    for i, u in enumerate(urls):
        try:
            p = pg.parse_url(u); t = pg.typo_analysis(p); f = pg.url_features(p, t)
            X.append(pg.feature_vector(f)); groups.append(p["registered"]); keep.append(i); P.append(p); T.append(t); F.append(f)
        except Exception:
            pass
    X = np.array(X, dtype=np.float32); groups = np.array(groups); y = y_all[keep]
    tr, va, te = split(groups, y, seed)
    cat = CatBoostClassifier(iterations=700, depth=6, learning_rate=0.08, random_seed=seed, verbose=0, thread_count=-1, early_stopping_rounds=60)
    cat.fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
    xg = XGBClassifier(n_estimators=700, early_stopping_rounds=60, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=seed)
    xg.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    pbar = (cat.predict_proba(X[te])[:, 1] + xg.predict_proba(X[te])[:, 1]) / 2
    yte = y[te]; run = {}
    # ---- (1) explanation stability
    n = min(2000, len(te)); Xs = X[te][:n]
    sc = cat.get_feature_importance(Pool(Xs), type="ShapValues")[:, :-1]
    sx = xg.get_booster().predict(xgb_lib.DMatrix(Xs), pred_contribs=True)[:, :-1]
    imp = (np.abs(sc).mean(0) + np.abs(sx).mean(0)) / 2
    run["global_importance"] = dict(zip(H, imp.tolist()))
    tot = imp.sum(); run["group_share"] = {g: float(sum(imp[H.index(f)] for f in fs) / tot) for g, fs in GROUPS.items()}
    top3 = lambda v: set(np.argsort(-np.abs(v))[:3])
    ov = [len(top3(a) & top3(b)) / 3 for a, b in zip(sc, sx)]
    rho = [stats.spearmanr(a, b).correlation for a, b in zip(sc, sx) if np.std(a) > 0 and np.std(b) > 0]
    sign = [np.mean(np.sign(a[list(top3(a))]) == np.sign(b[list(top3(a))])) for a, b in zip(sc, sx)]
    run["local_agreement"] = {"top3_overlap_mean": float(np.mean(ov)), "top3_identical_share": float(np.mean(np.array(ov) == 1)),
                              "spearman_mean": float(np.nanmean(rho)), "top3_sign_agreement": float(np.mean(sign))}
    # ---- (2) offline decision layer
    train_legit = set(groups[tr][y[tr] == 0]) | set(groups[va][y[va] == 0])
    trusted_set = train_legit | set(pg.BRAND_DOMAINS)
    Rs, ev_any, kap = [], [], []
    for k, i in enumerate(te):
        p, t, f = P[i], T[i], F[i]
        sig = pg.typo_signals(p, t)
        if f["hosting_platform"]: sig.append({"points": 6})
        if f["shortener"]: sig.append({"points": 8})
        trusted = (p["registered"] in trusted_set) and not f["hosting_platform"]
        r, kp = pg.combine_score(float(pbar[k]), [s["points"] for s in sig], trusted, False)
        Rs.append(r); ev_any.append(bool(sig)); kap.append(kp)
    Rs = np.array(Rs); ev_any = np.array(ev_any); kap = np.array(kap)
    def ops(score, thr):
        pr = score > thr
        return {"recall": float(pr[yte == 1].mean()), "fpr": float(pr[yte == 0].mean())}
    run["offline"] = {"auc_model": float(roc_auc_score(yte, pbar)), "auc_R": float(roc_auc_score(yte, Rs)),
        "ap_model": float(average_precision_score(yte, pbar)), "ap_R": float(average_precision_score(yte, Rs)),
        "model_at_60": ops(100 * pbar, 60), "R_at_60": ops(Rs, 60), "model_at_30": ops(100 * pbar, 30), "R_at_30": ops(Rs, 30),
        "evidence_share_phish": float(ev_any[yte == 1].mean()), "evidence_share_legit": float(ev_any[yte == 0].mean()),
        "trusted_share_legit": float((kap[yte == 0] == pg.KAPPA_TRUSTED).mean()), "trusted_share_phish": float((kap[yte == 1] == pg.KAPPA_TRUSTED).mean()),
        "bands": []}
    for lo, hi, nm in [(0, 30, "Low"), (31, 60, "Medium"), (61, 80, "High"), (81, 100, "Critical")]:
        m = (Rs >= lo) & (Rs <= hi)
        run["offline"]["bands"].append({"band": nm, "n": int(m.sum()), "phish": float(yte[m].mean()) if m.any() else None})
    R["runs"][str(seed)] = run
    json.dump(R, open("results_extra3.json", "w"), indent=1, default=float)
# cross-seed rank stability of global importance
imps = [np.array([R["runs"][str(s)]["global_importance"][f] for f in H]) for s in SEEDS]
rhos, jac = [], []
for a in range(len(SEEDS)):
    for b in range(a + 1, len(SEEDS)):
        rhos.append(stats.spearmanr(imps[a], imps[b]).correlation)
        ta, tb = set(np.argsort(-imps[a])[:10]), set(np.argsort(-imps[b])[:10]); jac.append(len(ta & tb) / len(ta | tb))
R["stability"] = {"spearman_pairs_mean": float(np.mean(rhos)), "spearman_pairs_min": float(np.min(rhos)), "top10_jaccard_mean": float(np.mean(jac)), "top10_jaccard_min": float(np.min(jac)),
                  "top10_in_all_seeds": [H[i] for i in set.intersection(*[set(np.argsort(-v)[:10]) for v in imps])]}
json.dump(R, open("results_extra3.json", "w"), indent=1, default=float)
print("done", round(time.time() - t0), "s")
