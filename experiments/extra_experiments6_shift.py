#!/usr/bin/env python3
"""Source-specific distribution shift (reviewer issue 4).
 (1) Diagnosis: how distinguishable are the legitimate sources from each other (adversarial validation), which URL
     properties differ, and which features drive the false alarms of the real-versus-real model on CrUX origins.
 (2) Mitigation: leave-one-source-out (LOSO) training with a source-balanced mixture of the remaining legitimate
     sources, for three feature views: full (43 features), host-only (23 features computed from the host with a
     leading 'www.' removed, i.e. invariant to scheme, 'www.' and path).
Ten seeds (42-51).  Run next to phishguard.py:  EXT=/path python extra_experiments6_shift.py -> results_shift.json"""
import csv, gzip, json, os, random, re, time
import numpy as np
import phishguard as pg
pg.synth_legit_domain = lambda rng: "google.com"
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import xgboost as xgb_lib

EXT = os.environ.get("EXT", "/tmp/ds"); SEEDS = list(range(42, 52)); H = pg.FEATURES
HOST_F = ["host_len", "n_dots_host", "n_hyphens_host", "n_digits_host", "n_subdomains", "has_ip", "has_port", "punycode", "tld_abused", "tld_len",
          "shortener", "hosting_platform", "host_entropy", "kw_host", "longest_host_token", "avg_host_token", "typo_is_brand", "typo_min_dist",
          "typo_max_sim", "brand_in_label", "brand_in_sub", "homoglyph_hit", "same_label_other_tld"]
HI = [H.index(f) for f in HOST_F]
ws = lambda u: re.sub(r"^https?://", "", u.strip(), flags=re.I)
def with_scheme(u): u = u.strip(); return u if re.match(r"^https?://", u, re.I) else "http://" + u
SRC_LEGIT = {"Sahingoz legitimate": [with_scheme(u) for u in json.load(open(f"{EXT}/pdd/input/data_legitimate_36400.json"))],
             "Malicious-URL corpus legitimate": [with_scheme(r[0]) for r in csv.reader(open(f"{EXT}/Using-machine-learning-to-detect-malicious-URLs/data/data.csv", errors="ignore")) if len(r) == 2 and r[1] == "good"]}
crux = [(r[0], int(r[1])) for r in csv.reader(gzip.open(f"{EXT}/crux.csv.gz", "rt")) if r[0] != "origin"]
SRC_LEGIT["CrUX origins"] = [o for o, k in crux if k <= 10000 or k >= 500000]
PH_TEST = {"OpenPhish": [l.strip() for l in open(f"{EXT}/openphish/feed.txt") if l.startswith("http")],
           "Sahingoz phishing": [with_scheme(u) for u in json.load(open(f"{EXT}/pdd/input/data_phishing_37175.json"))]}

CACHE = {}
def item(u):
    if u in CACHE: return CACHE[u]
    try:
        p = pg.parse_url(u); x = pg.feature_vector(pg.url_features(p))
        host = re.sub(r"^www\.", "", p["host"]); po = pg.parse_url("http://" + host + "/"); xo = pg.feature_vector(pg.url_features(po))
        r = (p["registered"], np.array(x, np.float32), np.array([xo[i] for i in HI], np.float32), u)
    except Exception:
        r = None
    CACHE[u] = r; return r

def sample(urls, rng, n, exclude=frozenset(), cap=12):
    urls = list(dict.fromkeys(urls)); rng.shuffle(urls); cnt = {}; out = []
    for u in urls:
        it = item(u)
        if it is None or it[0] in exclude or cnt.get(it[0], 0) >= cap: continue
        cnt[it[0]] = cnt.get(it[0], 0) + 1; out.append(it)
        if len(out) >= n: break
    return out

def fit(X, y, g, seed):
    idx = np.arange(len(y)); tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(idx, y, g))
    c = CatBoostClassifier(iterations=700, depth=6, learning_rate=0.08, random_seed=seed, verbose=0, thread_count=-1, early_stopping_rounds=60).fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
    x = XGBClassifier(n_estimators=700, early_stopping_rounds=60, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=seed)
    x.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    return (lambda Z: (c.predict_proba(Z)[:, 1] + x.predict_proba(Z)[:, 1]) / 2), x

R = {"seeds": SEEDS, "describe": {}, "adv": {}, "fp_drivers": {}, "loso": {}}
t0 = time.time()
# ---------------- (1a) descriptive statistics of each source ----------------
rng = random.Random(0)
df = pg.build_dataset(per_class=10000, seed=42)
odns_gen = df.url[df.label == 0].tolist(); pdb_neutral = df.url[df.label == 1].tolist()
lines = [l for l in pg._read_lines(pg.CACHE / "phishing-links-ACTIVE.txt") if l.lower().startswith(("http://", "https://")) and len(l) <= 2000]
ALL = {"Phishing.Database (raw)": lines, "OpenDNS, generated paths": odns_gen, **SRC_LEGIT, **PH_TEST}
for nm, urls in ALL.items():
    its = sample(urls, rng, 3000)
    us = [it[3] for it in its]
    R["describe"][nm] = {"n": len(us), "share_with_path": float(np.mean([bool(re.match(r"^https?://[^/?#]+/[^?#]+", u)) or "?" in u for u in us])),
                         "share_www": float(np.mean([ws(u).lower().startswith("www.") for u in us])),
                         "mean_url_len": float(np.mean([len(u) for u in us])), "mean_host_len": float(np.mean([it[1][H.index("host_len")] for it in its])),
                         "share_abused_tld": float(np.mean([it[1][H.index("tld_abused")] for it in its]))}
print("describe done", round(time.time() - t0), flush=True)
LEG = {"OpenDNS, generated paths": odns_gen, **SRC_LEGIT}
# ---------------- (1b) adversarial validation between legitimate sources (ten seeds) ----------------
names = list(LEG)
for a in range(len(names)):
    for b in range(a + 1, len(names)):
        aucs = {"full": [], "host-only": []}
        for seed in SEEDS:
            r2 = random.Random(seed)
            A = sample(LEG[names[a]], r2, 3000); B = sample(LEG[names[b]], r2, 3000, exclude={i[0] for i in A})
            its = A + B; y = np.array([0] * len(A) + [1] * len(B)); g = np.array([i[0] for i in its])
            tr, te = next(GroupShuffleSplit(1, test_size=0.3, random_state=seed).split(np.arange(len(y)), y, g))
            for view, k in (("full", 1), ("host-only", 2)):
                X = np.stack([i[k] for i in its])
                m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=-1, random_state=seed).fit(X[tr], y[tr])
                aucs[view].append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        R["adv"][f"{names[a]} vs {names[b]}"] = {v: [float(np.mean(x)), float(np.std(x, ddof=1))] for v, x in aucs.items()}
print("adv done", round(time.time() - t0), flush=True)
# ---------------- (1c) false-alarm drivers of the real-versus-real model on CrUX origins ----------------
r3 = random.Random(42)
P = sample(lines, r3, 10000); L = sample(SRC_LEGIT["Malicious-URL corpus legitimate"], r3, 10000)
its = P + L; y = np.array([1] * len(P) + [0] * len(L)); X = np.stack([i[1] for i in its]); g = np.array([i[0] for i in its])
pred, xm = fit(X, y, g, 42)
C = sample(SRC_LEGIT["CrUX origins"], r3, 2000, exclude=set(g)); XC = np.stack([i[1] for i in C])
contrib = xm.get_booster().predict(xgb_lib.DMatrix(XC), pred_contribs=True)[:, :-1].mean(0)
order = np.argsort(-contrib)[:6]
R["fp_drivers"] = {"flag_rate": float((pred(XC) >= .5).mean()), "top_mean_shap": [(H[i], float(contrib[i])) for i in order],
                   "crux_mean": {H[i]: float(XC[:, i].mean()) for i in order}, "train_legit_mean": {H[i]: float(X[y == 0][:, i].mean()) for i in order},
                   "train_phish_mean": {H[i]: float(X[y == 1][:, i].mean()) for i in order}}
print("drivers", R["fp_drivers"]["top_mean_shap"], flush=True)
# ---------------- (2) leave-one-legitimate-source-out with source-balanced mixtures ----------------
for seed in SEEDS:
    r = random.Random(seed); dfs = pg.build_dataset(per_class=10000, seed=seed)
    ph_tr = sample(dfs.url[dfs.label == 1].tolist(), r, 10000); odns = dfs.url[dfs.label == 0].tolist()
    pools = {"OpenDNS, generated paths": odns, **SRC_LEGIT}
    for held in pools:
        rest = [k for k in pools if k != held]
        lg = []
        for k in rest: lg += sample(pools[k], r, 10000 // len(rest), exclude={i[0] for i in ph_tr})
        its = ph_tr + lg; y = np.array([1] * len(ph_tr) + [0] * len(lg)); g = np.array([i[0] for i in its]); dom = set(g)
        test_leg = sample(pools[held], random.Random(seed + 100), 3000, exclude=dom)
        tests = {f"held-out legitimate: {held} (FPR)": test_leg}
        for k, v in PH_TEST.items(): tests[f"{k} (TPR)"] = sample(v, random.Random(seed + 200), 3000, exclude=dom)
        for view, kk in (("full", 1), ("host-only", 2)):
            X = np.stack([i[kk] for i in its]); pr, _ = fit(X, y, g, seed)
            res = {nm: float((pr(np.stack([i[kk] for i in t])) >= .5).mean()) for nm, t in tests.items() if t}
            ys = np.array([0] * len(test_leg) + [1] * sum(len(t) for nm, t in tests.items() if "TPR" in nm))
            Z = np.stack([i[kk] for i in test_leg] + [i[kk] for nm, t in tests.items() if "TPR" in nm for i in t])
            res["external AUC"] = float(roc_auc_score(ys, pr(Z)))
            R["loso"].setdefault(f"{held}|{view}", []).append(res)
    json.dump(R, open("results_shift.json", "w"), indent=1, default=float)
    print("seed", seed, round(time.time() - t0), flush=True)
json.dump(R, open("results_shift.json", "w"), indent=1, default=float)
print("done", round(time.time() - t0), "s")
