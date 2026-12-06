#!/usr/bin/env python3
"""Reproduces every table and figure of the PhishGuard manuscript.
Put this file next to phishguard.py and run:  python paper_experiments.py   (about 10-15 minutes)
Writes results.json. Uses the same data pipeline, features and hyper-parameters as phishguard.py."""
import json, math, os, platform, random, re, sys, time
import numpy as np
import phishguard as pg
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier, Pool
from xgboost import XGBClassifier
import xgboost as xgb_lib
try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

SEEDS = list(range(42, 52))   # ten seeds
PER_CLASS = int(os.environ.get("PER_CLASS", 10000))
# Primary protocol uses ONLY real legitimate domains (no synthetic long-tail hostnames):
pg.synth_legit_domain = lambda rng: "google.com"      # duplicates are removed by build_dataset -> no synthetic domains

def featurize(urls):
    X, groups, keep = [], [], []
    for i, u in enumerate(urls):
        try:
            p = pg.parse_url(u)
            X.append(pg.feature_vector(pg.url_features(p)))
            groups.append(p["registered"]); keep.append(i)
        except Exception:
            pass
    return np.array(X, dtype=np.float32), np.array(groups), np.array(keep)

def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    bins = np.linspace(0, 1, 11); ece = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & ((p < b) if b < 1 else (p <= b))
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p), fpr=fp / max(fp + tn, 1), fnr=fn / max(fn + tp, 1),
                mcc=matthews_corrcoef(y, pred), brier=brier_score_loss(y, p), ece=ece, tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))

def new_cat(seed): return CatBoostClassifier(iterations=700, depth=6, learning_rate=0.08, loss_function="Logloss", random_seed=seed, verbose=0, thread_count=-1, early_stopping_rounds=60)
def new_xgb(seed, early=True):
    kw = dict(n_estimators=700, early_stopping_rounds=60) if early else dict(n_estimators=300)
    return XGBClassifier(max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=seed, **kw)

def split(groups, y, seed):
    idx = np.arange(len(y))
    tr, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=seed).split(idx, y, groups))
    t2, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(tr, y[tr], groups[tr]))
    return tr[t2], tr[va], te

H = pg.FEATURES
PATH_F = {"path_len", "query_len", "n_slashes", "n_qmarks", "n_equals", "n_amps", "n_percent", "n_underscores", "double_slash_path",
          "path_entropy", "kw_path", "n_path_segments", "path_script_ext", "path_risky_ext", "brand_in_path"}
TYPO_F = set(pg.TYPO_FEATURES)
cols = lambda keep: [i for i, f in enumerate(H) if keep(f)]
ABL = {"Host-level lexical only": cols(lambda f: f not in PATH_F and f not in TYPO_F),
       "Host + path lexical": cols(lambda f: f not in TYPO_F),
       "Typo-squatting features only": cols(lambda f: f in TYPO_F),
       "Full feature set (lexical + typo-squatting)": cols(lambda f: True)}

R = {"seeds": SEEDS, "per_class": PER_CLASS, "runs": {}, "env": {}}
if os.path.exists("results.json"):          # resume after an interruption
    R["runs"].update(json.load(open("results.json")).get("runs", {}))
t_all = time.time()
for seed in SEEDS:
    if str(seed) in R["runs"]:
        continue
    print(f"=== seed {seed} ===", flush=True)
    df = pg.build_dataset(per_class=PER_CLASS, seed=seed)
    urls = df.url.tolist(); y_all = df.label.values
    X, groups, keep = featurize(urls); y = y_all[keep]; urls = [urls[i] for i in keep]
    tr, va, te = split(groups, y, seed)
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]
    run = {"n": int(len(y)), "n_phish": int(y.sum()), "n_legit": int((1 - y).sum()), "n_train": len(tr), "n_val": len(va), "n_test": len(te),
           "domains_phish": int(len(set(groups[y == 1]))), "domains_legit": int(len(set(groups[y == 0]))), "models": {}, "ablation": {}}
    cat = new_cat(seed); cat.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
    xg = new_xgb(seed); xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    P = {}
    P["CatBoost"] = cat.predict_proba(Xte)[:, 1]; P["XGBoost"] = xg.predict_proba(Xte)[:, 1]
    P["CatBoost + XGBoost (soft vote)"] = (P["CatBoost"] + P["XGBoost"]) / 2
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed).fit(Xtr, ytr); P["Random Forest"] = rf.predict_proba(Xte)[:, 1]
    if LGBMClassifier:
        lg = LGBMClassifier(n_estimators=400, learning_rate=0.08, random_state=seed, verbose=-1).fit(Xtr, ytr); P["LightGBM"] = lg.predict_proba(Xte)[:, 1]
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xtr, ytr); P["Logistic Regression"] = lr.predict_proba(Xte)[:, 1]
    tv = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=150000, sublinear_tf=True, lowercase=True)
    Ttr = tv.fit_transform([urls[i] for i in tr]); Tte = tv.transform([urls[i] for i in te])
    cl = LogisticRegression(max_iter=3000, solver="liblinear").fit(Ttr, ytr); P["Char n-gram TF-IDF + LR"] = cl.predict_proba(Tte)[:, 1]
    for k, p in P.items():
        run["models"][k] = metrics(yte, p)
    for name, c in ABL.items():
        m = new_xgb(seed); m.fit(Xtr[:, c], ytr, eval_set=[(Xva[:, c], yva)], verbose=False)
        run["ablation"][name] = metrics(yte, m.predict_proba(Xte[:, c])[:, 1])
    if seed == SEEDS[0]:
        # ROC points, McNemar, bootstrap CI, band table, SHAP, latency, dataset stats
        run["roc"] = {}
        for k, p in P.items():
            fpr, tpr, _ = roc_curve(yte, p); sel = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
            run["roc"][k] = {"fpr": fpr[sel].tolist(), "tpr": tpr[sel].tolist()}
        pred = {k: (p >= .5).astype(int) for k, p in P.items()}
        def mcnemar(a, b):
            ca, cb = pred[a] == yte, pred[b] == yte
            n01 = int(((~ca) & cb).sum()); n10 = int((ca & (~cb)).sum())
            chi = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1)
            return {"a_only_correct": n10, "b_only_correct": n01, "chi2": chi, "p": float(stats.chi2.sf(chi, 1))}
        sv = "CatBoost + XGBoost (soft vote)"
        run["mcnemar"] = {f"{sv} vs {o}": mcnemar(sv, o) for o in P if o != sv}
        rng = np.random.RandomState(seed); fs = []; ac = []
        for _ in range(1000):
            i = rng.randint(0, len(yte), len(yte)); fs.append(f1_score(yte[i], pred[sv][i])); ac.append(accuracy_score(yte[i], pred[sv][i]))
        run["bootstrap_ci"] = {"f1": [float(np.percentile(fs, 2.5)), float(np.percentile(fs, 97.5))], "accuracy": [float(np.percentile(ac, 2.5)), float(np.percentile(ac, 97.5))]}
        sc = (P[sv] * 100)
        bands = []
        for lo, hi, nm in [(0, 30, "Low (0-30)"), (31, 60, "Medium (31-60)"), (61, 80, "High (61-80)"), (81, 100, "Critical (81-100)")]:
            m = (sc >= lo) & (sc < hi + 1) if hi < 100 else (sc >= lo)
            bands.append({"band": nm, "n": int(m.sum()), "phishing_fraction": float(yte[m].mean()) if m.any() else None})
        run["bands"] = bands
        shap_c = cat.get_feature_importance(Pool(Xte[:2000]), type="ShapValues")[:, :-1]
        shap_x = xg.get_booster().predict(xgb_lib.DMatrix(Xte[:2000]), pred_contribs=True)[:, :-1]
        imp = (np.abs(shap_c).mean(0) + np.abs(shap_x).mean(0)) / 2
        run["shap_top"] = sorted(zip(H, imp.tolist()), key=lambda t: -t[1])[:15]
        # latency
        sample = urls[:2000]; t0 = time.perf_counter()
        for u in sample:
            p_ = pg.parse_url(u); pg.feature_vector(pg.url_features(p_))
        feat_ms = (time.perf_counter() - t0) / len(sample) * 1000
        t0 = time.perf_counter(); cat.predict_proba(Xte); cb_ms = (time.perf_counter() - t0) / len(Xte) * 1000
        t0 = time.perf_counter(); xg.predict_proba(Xte); xb_ms = (time.perf_counter() - t0) / len(Xte) * 1000
        t0 = time.perf_counter()
        for i in range(200): cat.predict_proba(Xte[i:i + 1]); xg.predict_proba(Xte[i:i + 1])
        single_ms = (time.perf_counter() - t0) / 200 * 1000
        t0 = time.perf_counter()
        for i in range(50): cat.get_feature_importance(Pool(Xte[i:i + 1]), type="ShapValues"); xg.get_booster().predict(xgb_lib.DMatrix(Xte[i:i + 1]), pred_contribs=True)
        shap_ms = (time.perf_counter() - t0) / 50 * 1000
        run["latency_ms"] = {"feature_extraction": feat_ms, "catboost_batch_per_url": cb_ms, "xgboost_batch_per_url": xb_ms, "both_models_single_url": single_ms, "shap_single_url": shap_ms}
        # dataset statistics
        ph = [pg.parse_url(u) for u in urls if True][:0]
        L = np.array([len(u) for u in urls]); run["stats"] = {"mean_len_phish": float(L[y == 1].mean()), "mean_len_legit": float(L[y == 0].mean()),
            "https_phish": float(np.mean([u.lower().startswith("https") for u, l in zip(urls, y) if l == 1])), "https_legit": float(np.mean([u.lower().startswith("https") for u, l in zip(urls, y) if l == 0])),
            "hosting_platform_phish": float(Xte[:, H.index("hosting_platform")][yte == 1].mean()), "abused_tld_phish": float(Xte[:, H.index("tld_abused")][yte == 1].mean()), "abused_tld_legit": float(Xte[:, H.index("tld_abused")][yte == 0].mean())}
        # ---- shortcut experiment: naive protocol vs path-neutral protocol (XGBoost, fixed 300 trees) ----
        rng2 = random.Random(seed)
        lines = [l for l in pg._read_lines(pg.CACHE / "phishing-links-ACTIVE.txt") if l.lower().startswith(("http://", "https://")) and len(l) <= 2000]
        rng2.shuffle(lines); cnt = {}; naive_ph = []
        for l in lines:
            try: p_ = pg.parse_url(l)
            except ValueError: continue
            if cnt.get(p_["registered"], 0) >= 12: continue
            cnt[p_["registered"]] = cnt.get(p_["registered"], 0) + 1; naive_ph.append(l)
            if len(naive_ph) >= PER_CLASS: break
        doms = [d for d in pg._read_lines(pg.CACHE / "opendns-top-domains.txt") if re.fullmatch(r"[a-z0-9.\-]+\.[a-z]{2,}", d)]
        naive_lg = ["https://" + d for d in doms[:PER_CLASS]]
        nurls = naive_ph + naive_lg; ny = np.array([1] * len(naive_ph) + [0] * len(naive_lg))
        NX, ng, nk = featurize(nurls); ny = ny[nk]
        te_groups = set(groups[te]); mte = np.array([g in te_groups for g in ng])
        tr_groups_ok = ~mte
        m_n = new_xgb(seed, early=False).fit(NX[tr_groups_ok], ny[tr_groups_ok])
        # neutral model restricted to same domains (train on neutral rows whose domain not in the test domains)
        mtr_n = np.array([g not in te_groups for g in groups])
        m_p = new_xgb(seed, early=False).fit(X[mtr_n], y[mtr_n])
        R_short = {}
        for tn_, mdl in (("trained on naive protocol", m_n), ("trained on path-neutral protocol", m_p)):
            R_short[tn_] = {"tested on naive protocol": metrics(ny[mte], mdl.predict_proba(NX[mte])[:, 1]),
                            "tested on path-neutral protocol": metrics(yte, mdl.predict_proba(Xte)[:, 1])}
        run["shortcut"] = R_short; run["shortcut_n"] = {"naive_test": int(mte.sum()), "naive_train": int(tr_groups_ok.sum())}
    R["runs"][str(seed)] = run
    json.dump(R, open("results.json", "w"), indent=1, default=float)

# ---- typo-squatting module evaluation (independent of ML) ----
def kb_neighbors():
    rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]; nb = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            n = []
            if c > 0: n.append(row[c - 1])
            if c < len(row) - 1: n.append(row[c + 1])
            nb[ch] = n
    return nb
NB = kb_neighbors(); KW = ["login", "secure", "verify", "support", "account"]
HOMO = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і"}
LEET = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}
def variants(label, suffix):
    v = {k: [] for k in ["omission", "duplication", "transposition", "keyboard substitution", "digit (leet) substitution", "unicode homoglyph", "hyphen + keyword", "keyword appended", "TLD swap", "brand in subdomain"]}
    for i in range(1, len(label) - 1): v["omission"].append(label[:i] + label[i + 1:] + "." + suffix)
    for i in range(1, len(label)): v["duplication"].append(label[:i] + label[i - 1] + label[i:] + "." + suffix)
    for i in range(len(label) - 1):
        if label[i] != label[i + 1]: v["transposition"].append(label[:i] + label[i + 1] + label[i] + label[i + 2:] + "." + suffix)
    for i, ch in enumerate(label):
        for n in NB.get(ch, [])[:1]: v["keyboard substitution"].append(label[:i] + n + label[i + 1:] + "." + suffix)
        if ch in LEET: v["digit (leet) substitution"].append(label[:i] + LEET[ch] + label[i + 1:] + "." + suffix)
        if ch in HOMO:
            try: v["unicode homoglyph"].append((label[:i] + HOMO[ch] + label[i + 1:] + "." + suffix).encode("idna").decode())
            except Exception: pass
    for kw in KW:
        v["hyphen + keyword"] += [f"{label}-{kw}.com", f"{kw}-{label}.net"]; v["keyword appended"].append(f"{label}{kw}.com")
    for t in ["com", "net", "xyz", "top", "info"]:
        if t != suffix: v["TLD swap"].append(f"{label}.{t}")
    v["brand in subdomain"] += [f"{label}.{suffix}.secure-verify.tk", f"login.{label}.{suffix}.account-check.xyz"]
    return v
tr = {}; per_type = {k: [0, 0, 0] for k in ["omission", "duplication", "transposition", "keyboard substitution", "digit (leet) substitution", "unicode homoglyph", "hyphen + keyword", "keyword appended", "TLD swap", "brand in subdomain"]}
n_brands = 0
for lab, domains in pg.BRANDS:
    if len(lab) < 5: continue
    for d in domains:
        ext = pg._tld(d)
        if ext.domain != lab: continue
        n_brands += 1
        for typ, lst in variants(ext.domain, ext.suffix).items():
            for host in set(lst):
                try: p = pg.parse_url("https://" + host)
                except ValueError: continue
                if p["registered"] in pg.BRAND_DOMAINS: continue
                t = pg.typo_analysis(p); det = any([t["homoglyph"], t["close_typo"], t["brand_in_sub"], t["brand_in_label"], t["same_label_other_tld"]])
                ok = det and t["intended"] in domains
                per_type[typ][0] += 1; per_type[typ][1] += int(det); per_type[typ][2] += int(ok)
R["typo_eval"] = {k: {"n": v[0], "detected": v[1], "correct_suggestion": v[2]} for k, v in per_type.items()}; R["typo_eval_brands"] = n_brands
doms = [d for d in pg._read_lines(pg.CACHE / "opendns-top-domains.txt") if re.fullmatch(r"[a-z0-9.\-]+\.[a-z]{2,}", d)]
flag = []; n = 0
for d in doms:
    p = pg.parse_url("https://" + d)
    if p["registered"] in pg.BRAND_DOMAINS: continue
    n += 1; t = pg.typo_analysis(p)
    if any([t["homoglyph"], t["close_typo"], t["brand_in_sub"], t["brand_in_label"]]): flag.append((d, t["kind"], t["best_brand"]))
R["typo_fpr"] = {"n_legit_domains": n, "flagged": len(flag), "examples": flag[:12]}
# ---- environment ----
import sklearn, catboost, xgboost
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][:1]
mem = [l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]
R["env"] = {"python": sys.version.split()[0], "os": platform.platform(), "cpu": cpu[0] if cpu else platform.processor(), "cores": os.cpu_count(), "ram_gb": round(int(mem) / 1048576, 1),
            "numpy": np.__version__, "scikit-learn": sklearn.__version__, "catboost": catboost.__version__, "xgboost": xgboost.__version__, "seconds": round(time.time() - t_all)}
json.dump(R, open("results.json", "w"), indent=1, default=float)
print("done", R["env"])
