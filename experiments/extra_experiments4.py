#!/usr/bin/env python3
"""Revision experiments (reviewer issues 1, 3, 4):
  A/B  cross-source evaluation and retraining with independently collected legitimate URLs that carry real paths
  C    learned, calibrated fusion of model outputs and offline evidence versus the expert decision equation
  D    ten seeds, corrected resampled t-test (Nadeau & Bengio) for the in-distribution comparison
External data (set EXT, default /tmp/ds):
  pdd/input/data_legitimate_36400.json, pdd/input/data_phishing_37175.json   (Sahingoz et al. 2019, GitHub ebubekirbbr/pdd)
  Using-machine-learning-to-detect-malicious-URLs/data/data.csv              (GitHub faizann24; 'good' URLs only)
  openphish/feed.txt                                                          (GitHub openphish/public_feed)
  crux.csv.gz                                                                 (GitHub zakird/crux-top-lists, data/global/current.csv.gz)
Run next to phishguard.py:  EXT=/path python extra_experiments4.py  -> results_extra4.json"""
import csv, gzip, json, os, random, re, time
import numpy as np
import phishguard as pg
pg.synth_legit_domain = lambda rng: "google.com"
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score, brier_score_loss, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

EXT = os.environ.get("EXT", "/tmp/ds")
SEEDS = list(range(42, 52))
N = 10000

# ---------------- external sources ----------------
def with_scheme(u):
    u = u.strip()
    return u if re.match(r"^https?://", u, re.I) else "http://" + u
pdd_legit = [with_scheme(u) for u in json.load(open(f"{EXT}/pdd/input/data_legitimate_36400.json"))]
pdd_phish = [with_scheme(u) for u in json.load(open(f"{EXT}/pdd/input/data_phishing_37175.json"))]
fz_good = [with_scheme(r[0]) for r in csv.reader(open(f"{EXT}/Using-machine-learning-to-detect-malicious-URLs/data/data.csv", errors="ignore")) if len(r) == 2 and r[1] == "good"]
op_feed = [l.strip() for l in open(f"{EXT}/openphish/feed.txt", errors="ignore") if l.strip().lower().startswith(("http://", "https://"))]
crux_pop, crux_tail = [], []
for r in csv.reader(gzip.open(f"{EXT}/crux.csv.gz", "rt")):
    if r[0] == "origin": continue
    rk = int(r[1])
    if rk <= 10000: crux_pop.append(r[0])
    elif rk >= 500000: crux_tail.append(r[0])
print("sources", {k: len(v) for k, v in dict(pdd_legit=pdd_legit, pdd_phish=pdd_phish, fz_good=fz_good, op=op_feed, crux_pop=crux_pop, crux_tail=crux_tail).items()}, flush=True)

FEAT_CACHE = {}
def parse_all(urls):
    out = []
    for u in urls:
        if u in FEAT_CACHE: out.append(FEAT_CACHE[u]); continue
        try:
            p = pg.parse_url(u); t = pg.typo_analysis(p); f = pg.url_features(p, t)
            item = (u, p["registered"], np.array(pg.feature_vector(f), dtype=np.float32), p, t, f)
        except Exception:
            item = None
        FEAT_CACHE[u] = item; out.append(item)
    return [x for x in out if x is not None]

def capped(urls, rng, n, cap=12):
    urls = list(dict.fromkeys(urls)); rng.shuffle(urls); cnt = {}; out = []
    for u in urls:
        it = parse_all([u]); it = it[0] if it else None
        if it is None or cnt.get(it[1], 0) >= cap: continue
        cnt[it[1]] = cnt.get(it[1], 0) + 1; out.append(it)
        if len(out) >= n: break
    return out

def new_cat(s): return CatBoostClassifier(iterations=700, depth=6, learning_rate=0.08, random_seed=s, verbose=0, thread_count=-1, early_stopping_rounds=60)
def new_xgb(s): return XGBClassifier(n_estimators=700, early_stopping_rounds=60, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=s)

def gsplit(groups, y, seed):
    idx = np.arange(len(y))
    tr, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=seed).split(idx, y, groups))
    t2, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(tr, y[tr], groups[tr]))
    return tr[t2], tr[va], te

def thr_at_fpr(y, p, a):
    fpr, tpr, th = roc_curve(y, p); ok = np.where(fpr <= a)[0]; return th[ok[-1]]

def ece(y, p):
    b = np.linspace(0, 1, 11); e = 0.0
    for lo, hi in zip(b[:-1], b[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)

KINDS = ["homoglyph", "close_typo", "brand_in_sub", "brand_in_label", "same_label_other_tld", "brand_in_path"]
def evidence(items, trusted_set):
    E, pts = [], []
    for it in items:
        u, reg, x, p, t, f = it
        sig = pg.typo_signals(p, t)
        v = [0 if t["is_brand"] else int(bool(t[k])) for k in KINDS] + [int(f["hosting_platform"]), int(f["shortener"]), int(reg in trusted_set and not f["hosting_platform"])]
        pp = [s["points"] for s in sig] + ([6] if f["hosting_platform"] else []) + ([8] if f["shortener"] else [])
        E.append(v); pts.append(pp)
    return np.array(E, dtype=float), pts

def eq_score(pbar, pts, E):
    return np.array([pg.combine_score(float(pb), pp, bool(e[-1]), False)[0] for pb, pp, e in zip(pbar, pts, E)]) / 100.0

def fuse_X(pc, px, E):
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    return np.column_stack([lg(pc), lg(px), E])

def build_config(cfg, seed):
    """returns list of (item, label) for the training corpus of a configuration"""
    rng = random.Random(seed)
    df = pg.build_dataset(per_class=N, seed=seed)          # path-neutral PDB + OpenDNS (original protocol)
    base = list(zip(parse_all(df.url.tolist()), df.label.values))
    base = [(it, y) for it, y in base if it is not None]
    if cfg == "T1":
        return base
    if cfg == "T2":   # legitimate class: half OpenDNS (generated paths), half real URLs with real paths (faizann 'good')
        ph = [b for b in base if b[1] == 1]; lg = [b for b in base if b[1] == 0]; rng.shuffle(lg)
        return ph + lg[:N // 2] + [(it, 0) for it in capped(fz_good, rng, N // 2)]
    if cfg == "T3":   # real versus real: raw Phishing.Database URLs against real legitimate URLs (faizann 'good')
        lines = [l for l in pg._read_lines(pg.CACHE / "phishing-links-ACTIVE.txt") if l.lower().startswith(("http://", "https://")) and len(l) <= 2000]
        return [(it, 1) for it in capped(lines, rng, N)] + [(it, 0) for it in capped(fz_good, rng, N)]

R = {"seeds": SEEDS, "runs": {}}
if os.path.exists("results_extra4.json"): R = json.load(open("results_extra4.json"))
t0 = time.time()
for seed in SEEDS:
    for cfg in ("T1", "T2", "T3"):
        key = f"{cfg}_{seed}"
        if key in R["runs"]: continue
        print(key, round(time.time() - t0), flush=True)
        data = build_config(cfg, seed)
        items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
        X = np.stack([it[2] for it in items])
        tr, va, te = gsplit(groups, y, seed)
        cat = new_cat(seed).fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
        xg = new_xgb(seed); xg.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        P = lambda Z: (cat.predict_proba(Z)[:, 1], xg.predict_proba(Z)[:, 1])
        run = {"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te))}
        # ---- D: in-distribution comparison (T1 only, ten seeds)
        pc_te, px_te = P(X[te]); pv_te = (pc_te + px_te) / 2
        if cfg == "T1":
            lgb = LGBMClassifier(n_estimators=400, learning_rate=0.08, random_state=seed, verbose=-1).fit(X[tr], y[tr])
            rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
            ind = {}
            for nm, p in (("CatBoost", pc_te), ("XGBoost", px_te), ("Soft vote", pv_te), ("LightGBM", lgb.predict_proba(X[te])[:, 1]), ("Random Forest", rf.predict_proba(X[te])[:, 1])):
                ind[nm] = {"f1": f1_score(y[te], p >= .5), "accuracy": accuracy_score(y[te], p >= .5), "auc": roc_auc_score(y[te], p), "ap": average_precision_score(y[te], p)}
            run["in_dist"] = ind
        else:
            run["in_dist"] = {"Soft vote": {"f1": f1_score(y[te], pv_te >= .5), "accuracy": accuracy_score(y[te], pv_te >= .5), "auc": roc_auc_score(y[te], pv_te)}}
        # ---- A/B: external, domain-disjoint test sets
        if True:
            train_dom = set(groups[tr]) | set(groups[va])
            rng = random.Random(1000 + seed)
            def ext(urls, n):
                c = [it for it in capped(urls, rng, n * 3) if it[1] not in train_dom]
                return c[:n]
            fz_test_pool = [u for u in fz_good]  # faizann domains seen in training are removed by ext()
            sets = {"OpenPhish (phish)": (ext(op_feed, 1000), 1), "Sahingoz phishing (phish)": (ext(pdd_phish, 3000), 1),
                    "Sahingoz legitimate, real paths": (ext(pdd_legit, 3000), 0), "faizann legitimate, real paths": (ext(fz_test_pool, 3000), 0),
                    "CrUX popular, origin": (ext(crux_pop, 1000), 0), "CrUX long tail, origin": (ext(crux_tail, 3000), 0)}
            pv_va = sum(P(X[va])) / 2
            t5 = thr_at_fpr(y[va], pv_va, 0.05)
            exres = {}; pooled_y, pooled_items = [], []
            for nm, (its, lab) in sets.items():
                if not its: continue
                Z = np.stack([it[2] for it in its]); pv = sum(P(Z)) / 2
                rate05 = float((pv >= .5).mean()); rate5 = float((pv >= t5).mean())
                exres[nm] = {"n": len(its), "label": lab, "positive_rate_t05": rate05, "positive_rate_val5fpr": rate5}
                pooled_y += [lab] * len(its); pooled_items += its
            run["external"] = exres; run["val5fpr_threshold"] = float(t5)
            # ---- C: learned fusion vs equation (T1 and T3)
            if cfg in ("T1", "T3"):
                trusted = set(groups[tr][y[tr] == 0]) | set(pg.BRAND_DOMAINS)   # training split only: validation/test domains are unseen, as in deployment for new sites
                def scores(its):
                    Z = np.stack([it[2] for it in its]); pc, px = P(Z); E, pts = evidence(its, trusted)
                    return pc, px, E, pts
                items_va = [items[i] for i in va]; items_te = [items[i] for i in te]
                pc, px, E, pts = scores(items_va)
                fus = LogisticRegression(C=1.0, max_iter=2000).fit(fuse_X(pc, px, E), y[va])
                Rva = eq_score((pc + px) / 2, pts, E)
                iso = IsotonicRegression(out_of_bounds="clip").fit(Rva, y[va])
                th = {"equation": thr_at_fpr(y[va], Rva, 0.05), "fusion": thr_at_fpr(y[va], fus.predict_proba(fuse_X(pc, px, E))[:, 1], 0.05)}
                fres = {}
                for evname, its, yy in (("in-distribution test", items_te, y[te]), ("pooled external", pooled_items, np.array(pooled_y))):
                    pc, px, E, pts = scores(its)
                    Req = eq_score((pc + px) / 2, pts, E); Fu = fus.predict_proba(fuse_X(pc, px, E))[:, 1]; Iso = iso.predict(Req)
                    d = {}
                    for nm, s in (("Model only", (pc + px) / 2), ("Equation (1)", Req), ("Isotonic-calibrated equation", Iso), ("Learned fusion", Fu)):
                        d[nm] = {"auc": roc_auc_score(yy, s), "ap": average_precision_score(yy, s), "brier": brier_score_loss(yy, s), "ece": ece(yy, s)}
                    for nm, s, t in (("Equation (1)", Req, th["equation"]), ("Learned fusion", Fu, th["fusion"])):
                        pr = s >= t; d[nm]["tpr_val5"] = float(pr[yy == 1].mean()); d[nm]["fpr_val5"] = float(pr[yy == 0].mean())
                    fres[evname] = d
                fres["coefficients"] = dict(zip(["logit p_Cat", "logit p_XGB"] + KINDS + ["hosting", "shortener", "trusted"], fus.coef_[0].tolist()))
                fres["intercept"] = float(fus.intercept_[0])
                run["fusion"] = fres
        R["runs"][key] = run
        json.dump(R, open("results_extra4.json", "w"), indent=1, default=float)
# ---- corrected resampled t-test (Nadeau & Bengio 2003) on ten T1 seeds
runs = [R["runs"][f"T1_{s}"] for s in SEEDS]
ratio = runs[0]["n_test"] / runs[0]["n_train"]; J = len(runs); out = {}
for o in ("CatBoost", "XGBoost", "LightGBM", "Random Forest"):
    d = np.array([r["in_dist"]["Soft vote"]["f1"] - r["in_dist"][o]["f1"] for r in runs])
    tstat = d.mean() / np.sqrt((1 / J + ratio) * d.var(ddof=1)) if d.var(ddof=1) > 0 else 0.0
    out[o] = {"mean_diff": float(d.mean()), "t": float(tstat), "p": float(2 * stats.t.sf(abs(tstat), J - 1)), "wins": int((d > 0).sum())}
R["corrected_t"] = out
json.dump(R, open("results_extra4.json", "w"), indent=1, default=float)
print("done", round(time.time() - t0), "s")
