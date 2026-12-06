#!/usr/bin/env python3
"""Additional experiments for the journal manuscript (operating points, evasion robustness, learning curve,
subgroup recall, reliability data).  Same data pipeline, features and hyper-parameters as paper_experiments.py.
Run next to phishguard.py and paper_experiments.py:  python extra_experiments.py   -> results_extra.json"""
import json, os, random, re, sys, time
import numpy as np
os.environ.setdefault("PER_CLASS", "10000")
import phishguard as pg
pg.synth_legit_domain = lambda rng: "google.com"
from sklearn.metrics import roc_curve, precision_recall_curve, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

SEEDS = list(range(42, 52))   # ten seeds
H = pg.FEATURES

def featurize(urls):
    X, groups, keep = [], [], []
    for i, u in enumerate(urls):
        try:
            p = pg.parse_url(u); X.append(pg.feature_vector(pg.url_features(p))); groups.append(p["registered"]); keep.append(i)
        except Exception:
            pass
    return np.array(X, dtype=np.float32), np.array(groups), np.array(keep)

def new_cat(seed): return CatBoostClassifier(iterations=700, depth=6, learning_rate=0.08, loss_function="Logloss", random_seed=seed, verbose=0, thread_count=-1, early_stopping_rounds=60)
def new_xgb(seed): return XGBClassifier(n_estimators=700, early_stopping_rounds=60, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=seed)

def split(groups, y, seed):
    idx = np.arange(len(y))
    tr, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=seed).split(idx, y, groups))
    t2, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(tr, y[tr], groups[tr]))
    return tr[t2], tr[va], te

def tpr_at_fpr(y, p, target):
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= target)[0]
    return float(tpr[ok[-1]]), float(thr[ok[-1]])

def fit_vote(Xtr, ytr, Xva, yva, seed):
    c = new_cat(seed); c.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
    x = new_xgb(seed); x.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return lambda X: (c.predict_proba(X)[:, 1] + x.predict_proba(X)[:, 1]) / 2

def scheme_host(u):
    m = re.match(r"^(https?://[^/?#]+)", u, re.I)
    return m.group(1) if m else u

R = {"seeds": SEEDS, "runs": {}}
t0 = time.time()
for seed in SEEDS:
    print("seed", seed, flush=True)
    df = pg.build_dataset(per_class=10000, seed=seed)
    urls = df.url.tolist(); y_all = df.label.values
    X, groups, keep = featurize(urls); y = y_all[keep]; urls = [urls[i] for i in keep]
    tr, va, te = split(groups, y, seed)
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
    predict = fit_vote(Xtr, ytr, Xva, yva, seed)
    p = predict(Xte); run = {}
    # 1. operating points chosen on the validation split, applied to the test split
    pva = predict(Xva)
    run["ap"] = float(average_precision_score(yte, p)); run["auc"] = float(roc_auc_score(yte, p))
    run["tpr_at_fpr_test"] = {}; run["val_threshold_operating_point"] = {}
    for t in (0.01, 0.05, 0.10):
        tp_, _ = tpr_at_fpr(yte, p, t); run["tpr_at_fpr_test"][str(t)] = tp_
        _, thr = tpr_at_fpr(yva, pva, t)                       # threshold from validation only
        pred = p >= thr
        fpr_t = float(pred[yte == 0].mean()); tpr_t = float(pred[yte == 1].mean())
        prec = float(yte[pred].mean()) if pred.any() else float("nan")
        run["val_threshold_operating_point"][str(t)] = {"threshold": float(thr), "test_fpr": fpr_t, "test_tpr": tpr_t, "test_precision": prec}
    # 2. reliability data (10 bins)
    bins = np.linspace(0, 1, 11); rel = []
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        rel.append({"lo": float(a), "hi": float(b), "n": int(m.sum()), "mean_p": float(p[m].mean()) if m.any() else None, "frac_pos": float(yte[m].mean()) if m.any() else None})
    run["reliability"] = rel
    # 3. evasion robustness on correctly specified phishing test URLs (URL-level, no network)
    te_urls = [urls[i] for i in te]
    ph_idx = np.where(yte == 1)[0]; lg_idx = np.where(yte == 0)[0]
    benign_paths = []
    for i in lg_idx:
        m = re.match(r"^https?://[^/?#]+(/.*)$", te_urls[i])
        if m and len(m.group(1)) > 8: benign_paths.append(m.group(1))
    rng = random.Random(seed)
    def detect(mod):
        vs = []
        for i in ph_idx:
            try: vs.append(mod(te_urls[i]))
            except Exception: vs.append(te_urls[i])
        Xv, _, kv = featurize(vs)
        return float((predict(Xv) >= 0.5).mean())
    base = float((p[ph_idx] >= 0.5).mean())
    run["evasion"] = {"baseline recall": base,
        "bare host (path removed)": detect(lambda u: scheme_host(u) + "/"),
        "benign path appended": detect(lambda u: scheme_host(u) + rng.choice(benign_paths)),
        "www. prefix added": detect(lambda u: re.sub(r"^(https?://)", r"\1www.", u, flags=re.I)),
        "forced https": detect(lambda u: re.sub(r"^http://", "https://", u, flags=re.I)),
        "benign path + www. + https": detect(lambda u: re.sub(r"^http://", "https://", scheme_host(u), flags=re.I).replace("://", "://www.", 1) + rng.choice(benign_paths))}
    # 4. learning curve: fraction of training domains
    lc = {}
    ug = np.unique(groups[tr]); rs = np.random.RandomState(seed)
    for frac in (0.1, 0.25, 0.5, 1.0):
        sel = set(rs.choice(ug, int(len(ug) * frac), replace=False)) if frac < 1 else set(ug)
        m = np.array([g in sel for g in groups[tr]])
        pr = fit_vote(Xtr[m], ytr[m], Xva, yva, seed)(Xte)
        lc[str(frac)] = {"n_train": int(m.sum()), "f1": float(f1_score(yte, pr >= 0.5)), "auc": float(roc_auc_score(yte, pr))}
    run["learning_curve"] = lc
    # 5. subgroup recall on phishing test URLs (soft vote, threshold 0.5)
    def sub(name, mask):
        mm = mask & (yte == 1)
        return {"n": int(mm.sum()), "recall": float((p[mm] >= 0.5).mean()) if mm.any() else None}
    f = lambda n: Xte[:, H.index(n)]
    has_path = np.array([bool(re.match(r"^https?://[^/?#]+/[^?#]+", u)) or ("?" in u) for u in te_urls])
    run["subgroups"] = {"hosting platform": sub("", f("hosting_platform") > 0), "abused TLD": sub("", f("tld_abused") > 0),
        "https": sub("", np.array([u.lower().startswith("https") for u in te_urls])), "http": sub("", np.array([u.lower().startswith("http:") for u in te_urls])),
        "path present": sub("", has_path), "bare host": sub("", ~has_path), "brand-typo flag (typo_min_dist<=2)": sub("", f("typo_min_dist") <= 2)}
    R["runs"][str(seed)] = run
    json.dump(R, open("results_extra.json", "w"), indent=1, default=float)
print("done", round(time.time() - t0), "s")
