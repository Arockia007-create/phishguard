#!/usr/bin/env python3
"""Second-round revision experiments (ten seeds). CatBoost, the deployed model, is the primary model throughout;
the soft vote is kept as a secondary column.
  E1  cross-source evaluation of T1/T2/T3 (CatBoost, soft vote); for T1 also the character CNN and the char n-gram model
  E2  detection by month of first appearance in OpenPhish (stability check; T1 and T3)
  E3  inexpensive URL edits and subgroup recall (T1)
  E4  leave-one-legitimate-source-out training (full and host-only features)
  E5  chronological split inside OpenPhish, with the path-neutral construction rebuilt from OpenPhish paths
      (the legitimate class receives paths drawn from the training phishing URLs, as in T1), plus the earlier construction
  E6  form-matched protocol and a size-matched random domain-grouped subsample of the path-neutral data
  E7  learning curve of CatBoost
  E8  group-wise deletion test of the explanations (whole feature groups, CatBoost)
Run:  EXT=/tmp/ds python experiments/rev_E.py  -> results/rev_E.json (resumable per seed)"""
import collections, math, os, random, re, tempfile, time
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_common import pg, H
from catboost import Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

OUT = Path(__file__).resolve().parents[1] / "results" / "rev_E.json"
R = load(OUT, {"seeds": SEEDS, "runs": {}})
S = load_external(); OPH = S["op_hist"]
by_month = collections.defaultdict(list)
for u, d in OPH.items(): by_month[d[:7]].append(u)
MONTHS = sorted(m for m in by_month if m <= "2026-11")
LINES = pdb_lines()
GROUPS = {
    "Length and counts": ["url_len", "host_len", "path_len", "query_len", "n_dots_host", "n_hyphens_host", "n_digits_host", "n_digits_url",
                          "n_at", "n_slashes", "n_qmarks", "n_equals", "n_amps", "n_percent", "n_underscores", "double_slash_path"],
    "Host structure": ["n_subdomains", "has_ip", "has_port", "punycode", "tld_abused", "tld_len", "shortener", "hosting_platform"],
    "Randomness and ratios": ["host_entropy", "path_entropy", "digit_ratio", "special_ratio"],
    "Keywords and tokens": ["kw_host", "kw_path", "longest_host_token", "avg_host_token"],
    "Path and file type": ["n_path_segments", "path_script_ext", "path_risky_ext"],
    "Typosquatting and brand": list(pg.TYPO_FEATURES)}
GIDX = [[H.index(f) for f in v] for v in GROUPS.values()]
HOST_F = ["host_len", "n_dots_host", "n_hyphens_host", "n_digits_host", "n_subdomains", "has_ip", "has_port", "punycode", "tld_abused", "tld_len",
          "shortener", "hosting_platform", "host_entropy", "kw_host", "longest_host_token", "avg_host_token", "typo_is_brand", "typo_min_dist",
          "typo_max_sim", "brand_in_label", "brand_in_sub", "homoglyph_hit", "same_label_other_tld"]
HI = [H.index(f) for f in HOST_F]
HOSTONLY = {}
def hostonly(it):
    u = it[0]
    if u not in HOSTONLY:
        host = re.sub(r"^www\.", "", it[3]["host"]); po = pg.parse_url("http://" + host + "/")
        xo = pg.feature_vector(pg.url_features(po)); HOSTONLY[u] = np.array([xo[i] for i in HI], np.float32)
    return HOSTONLY[u]

def pair(X, y, g, seed):
    """CatBoost and XGBoost with an internal grouped early-stopping split; returns (catboost fn, vote fn)."""
    idx = np.arange(len(y)); tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(idx, y, g))
    c, x = fit_pair(X[tr], y[tr], X[va], y[va], seed)
    cf = lambda Z: c.predict_proba(Z)[:, 1]
    return cf, (lambda Z: (cf(Z) + x.predict_proba(Z)[:, 1]) / 2), c

def kn(p, lab=None): return [int((p >= 0.5).sum()), int(len(p))]

def build(cfg, seed):
    rng = random.Random(seed)
    base = [(it, y) for it, y in t1_items(seed)]
    if cfg == "T1": return base
    if cfg == "T2":
        ph = [b for b in base if b[1] == 1]; lg = [b for b in base if b[1] == 0]; rng.shuffle(lg)
        return ph + lg[:N // 2] + [(it, 0) for it in capped(S["fz_good"], rng, N // 2)]
    return [(it, 1) for it in capped(LINES, rng, N)] + [(it, 0) for it in capped(S["fz_good"], rng, N)]

def pathneutral_from(urls, seed):
    """Path-neutral construction (Algorithm 2) with the given phishing URLs as feed: phishing hosts and the legitimate
    OpenDNS domains both receive paths drawn from these URLs."""
    fd, fn = tempfile.mkstemp(suffix=".txt"); os.close(fd); Path(fn).write_text("\n".join(urls))
    try:
        df = pg.build_dataset(per_class=N, phish_file=fn, seed=seed)
    finally:
        os.unlink(fn)
    return [(it, int(y)) for it, y in ((parse_one(u), y) for u, y in zip(df.url.tolist(), df.label.values)) if it is not None]

from rev_nn import train_char
def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

t0 = time.time()

for seed in SEEDS:
    key = str(seed)
    if key in R["runs"]: continue
    print(f"=== seed {seed} ({time.time() - t0:.0f}s)", flush=True)
    run = {}
    rng_ext_seed = 1000 + seed
    SETS = [("OpenPhish feed 30 Nov. 2026", S["op_feed"], 1000, 1), ("OpenPhish Nov. 2026 (enlarged)", by_month["2026-11"], 3000, 1),
            ("Sahingoz phishing", S["pdd_phish"], 3000, 1), ("Sahingoz legitimate", S["pdd_legit"], 3000, 0),
            ("FZ-benign", S["fz_good"], 3000, 0), ("CrUX popular", S["crux_pop"], 1000, 0), ("CrUX long tail", S["crux_tail"], 3000, 0)]
    for cfg in ("T1", "T2", "T3"):
        data = build(cfg, seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
        X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed)
        cat, xg = fit_pair(X[tr], y[tr], X[va], y[va], seed)
        M = {"CatBoost": lambda Z: cat.predict_proba(Z)[:, 1], "Soft vote": lambda Z: (cat.predict_proba(Z)[:, 1] + xg.predict_proba(Z)[:, 1]) / 2}
        train_dom = set(groups[tr]) | set(groups[va]); rng = random.Random(rng_ext_seed)
        ext_sets = [(nm, capped(pool, rng, n, exclude=train_dom), lab) for nm, pool, n, lab in SETS]
        r = {"in_dist": {k: metrics(y[te], f(X[te])) for k, f in M.items()}, "external": {}}
        if cfg == "T1":
            urls = [it[0] for it in items]
            tv = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=150000, sublinear_tf=True, lowercase=True)
            Ttr = tv.fit_transform([urls[i] for i in tr]); ng = LogisticRegression(max_iter=3000, solver="liblinear").fit(Ttr, y[tr])
            texts = [[it[0] for it in its] for _, its, _ in ext_sets]
            (p_cnn_te, *p_cnn_ext), _ = train_char("cnn", [urls[i] for i in tr], y[tr], [urls[i] for i in va], y[va], [[urls[i] for i in te]] + texts, seed, epochs=6, maxlen=200)
            r["in_dist"]["Character CNN"] = metrics(y[te], p_cnn_te)
            r["in_dist"]["Char n-gram TF-IDF + LR"] = metrics(y[te], ng.predict_proba(tv.transform([urls[i] for i in te]))[:, 1])
        for j, (nm, its, lab) in enumerate(ext_sets):
            if not its: continue
            Z = np.stack([it[2] for it in its]); d = {"label": lab}
            for k in ("CatBoost", "Soft vote"): d[k] = kn(M[k](Z))
            if cfg == "T1":
                d["Character CNN"] = kn(p_cnn_ext[j]); d["Char n-gram TF-IDF + LR"] = kn(ng.predict_proba(tv.transform([it[0] for it in its]))[:, 1])
            r["external"][nm] = d
        if cfg in ("T1", "T3"):
            r["monthly"] = {}; rngm = random.Random(rng_ext_seed + 7)
            for mo in MONTHS:
                its = capped(by_month[mo], rngm, 1500, exclude=train_dom)
                if its:
                    Z = np.stack([it[2] for it in its]); r["monthly"][mo] = {k: kn(M[k](Z)) for k in ("CatBoost", "Soft vote")}
        if cfg == "T1":
            # ---- E3 edits and subgroups (phishing test URLs)
            te_urls = [items[i][0] for i in te]; yte = y[te]; ph = [u for u, l in zip(te_urls, yte) if l == 1]
            benign = [m.group(1) for u, l in zip(te_urls, yte) if l == 0 for m in [re.match(r"^https?://[^/?#]+(/.*)$", u)] if m and len(m.group(1)) > 8]
            rr = random.Random(seed)
            sh = lambda u: (re.match(r"^(https?://[^/?#]+)", u, re.I).group(1) if re.match(r"^(https?://[^/?#]+)", u, re.I) else u)
            edits = {"Unmodified": lambda u: u, "Path removed": lambda u: sh(u) + "/", "Benign path appended": lambda u: sh(u) + rr.choice(benign),
                     "www. prefix added": lambda u: re.sub(r"^(https?://)(?!www\.)", r"\1www.", u, flags=re.I),
                     "HTTPS forced": lambda u: re.sub(r"^http://", "https://", u, flags=re.I),
                     "Path + www. + HTTPS": lambda u: re.sub(r"^http://", "https://", sh(u), flags=re.I).replace("://", "://www.", 1) + rr.choice(benign)}
            r["edits"] = {}
            for nm, fn_ in edits.items():
                its = [parse_one(fn_(u)) or parse_one(u) for u in ph]; Z = np.stack([it[2] for it in its])
                r["edits"][nm] = {k: float((M[k](Z) >= .5).mean()) for k in ("CatBoost", "Soft vote")}
            Xp = X[te][yte == 1]; f = lambda n: Xp[:, H.index(n)]; tu = [u for u, l in zip(te_urls, yte) if l == 1]
            has_path = np.array([bool(re.match(r"^https?://[^/?#]+/[^?#]+", u)) or ("?" in u) for u in tu])
            masks = {"Abused suffix": f("tld_abused") > 0, "Shared-hosting platform": f("hosting_platform") > 0, "Brand distance <=2 edits": f("typo_min_dist") <= 2,
                     "Scheme HTTPS": np.array([u.lower().startswith("https") for u in tu]), "Scheme HTTP": np.array([u.lower().startswith("http:") for u in tu]),
                     "Path or query present": has_path, "Bare host": ~has_path}
            pc = M["CatBoost"](Xp); pv = M["Soft vote"](Xp)
            r["subgroups"] = {k: {"n": int(m.sum()), "CatBoost": float((pc[m] >= .5).mean()) if m.any() else None, "Soft vote": float((pv[m] >= .5).mean()) if m.any() else None} for k, m in masks.items()}
            # ---- E7 learning curve (CatBoost)
            ug = np.unique(groups[tr]); rs = np.random.RandomState(seed); lc = {}
            for frac in (0.1, 0.25, 0.5, 1.0):
                sel = set(rs.choice(ug, int(len(ug) * frac), replace=False)) if frac < 1 else set(ug)
                mm = np.array([g in sel for g in groups[tr]]); c2 = new_cat(seed).fit(X[tr][mm], y[tr][mm], eval_set=(X[va], y[va]), use_best_model=True)
                p2 = c2.predict_proba(X[te])[:, 1]; lc[str(frac)] = {"n_train": int(mm.sum()), "f1": float(f1_score(y[te], p2 >= .5)), "auc": float(roc_auc_score(y[te], p2))}
            r["learning_curve"] = lc
            # ---- E8 group-wise deletion (CatBoost)
            sel = te[:1000]; Xs = X[sel]; bg = X[tr]
            sh_ = cat.get_feature_importance(Pool(Xs), type="ShapValues")[:, :-1]
            gs = np.stack([np.abs(sh_[:, gi]).sum(1) for gi in GIDX], 1)              # |phi| summed per group
            lo = lambda Z: logit(cat.predict_proba(Z)[:, 1])
            base = lo(Xs); sign = np.where(base >= 0, 1.0, -1.0); rB = np.random.RandomState(0); B = bg[rB.randint(0, len(bg), 16)]
            def gdel(order_g, k):
                Xr = np.repeat(Xs[:, None, :], len(B), 1).copy()
                for i in range(len(Xs)):
                    for gj in order_g[i, :k]:
                        cols = GIDX[gj]; Xr[i][:, cols] = B[:, cols]
                l2 = lo(Xr.reshape(-1, Xs.shape[1])).reshape(len(Xs), len(B)).mean(1); return float(np.mean(sign * (base - l2)))
            og = np.argsort(-gs, 1); orand = np.argsort(np.random.RandomState(seed).rand(*gs.shape), 1)
            r["group_deletion"] = {"TreeSHAP order": {str(k): gdel(og, k) for k in (1, 2)}, "random order": {str(k): gdel(orand, k) for k in (1, 2)},
                                   "top_group_share": {g: float((og[:, 0] == j).mean()) for j, g in enumerate(GROUPS)}}
            # ---- E6 form-matched protocol and a size-matched random subsample
            def cell(it):
                h = it[3]["host"]; www = h.startswith("www.")
                return (min((len(h) - (4 if www else 0)) // 3, 15), it[3]["suffix"].split(".")[-1], www)
            cells = collections.defaultdict(lambda: [[], []])
            for i, (it, l) in enumerate(zip(items, y)): cells[cell(it)][l].append(i)
            rng4 = random.Random(seed); keep = []
            for c_, (l0, l1) in cells.items():
                k_ = min(len(l0), len(l1)); rng4.shuffle(l0); rng4.shuffle(l1); keep += l0[:k_] + l1[:k_]
            keep = np.array(sorted(keep))
            # size control: random registered domains of the path-neutral data until the same number of URLs is reached
            ud = list(dict.fromkeys(groups)); random.Random(seed + 9).shuffle(ud); chosen = set(); cnt = 0
            per = collections.Counter(groups)
            for g_ in ud:
                if cnt >= len(keep): break
                chosen.add(g_); cnt += per[g_]
            ctrl = np.array([i for i in range(len(y)) if groups[i] in chosen])
            r["matched"] = {}
            for nm_, ids in (("form-matched", keep), ("size control", ctrl)):
                Xm, ym, gm = X[ids], y[ids], groups[ids]; mtr, mva, mte = gsplit(gm, ym, seed)
                c2, x2 = fit_pair(Xm[mtr], ym[mtr], Xm[mva], ym[mva], seed)
                fc = lambda Z: c2.predict_proba(Z)[:, 1]
                im = [items[i] for i in ids]; ph_te = [im[i] for i in mte if ym[i] == 1]
                ww = [parse_one(it[0].replace("://", "://www.", 1)) if "://www." not in it[0] else it for it in ph_te]; ww = [w_ if w_ is not None else it for w_, it in zip(ww, ph_te)]
                d = {"n": int(len(ids)), "n_train": int(len(mtr)), "in_dist": metrics(ym[mte], fc(Xm[mte])),
                     "recall": float((fc(np.stack([it[2] for it in ph_te])) >= .5).mean()), "recall_www": float((fc(np.stack([it[2] for it in ww])) >= .5).mean()), "external": {}}
                mdom = set(gm[mtr]) | set(gm[mva]); rng5 = random.Random(4000 + seed)
                for nm, pool, n, lab in SETS[1:]:
                    its = capped(pool, rng5, n, exclude=mdom); d["external"][nm] = kn(fc(np.stack([it[2] for it in its])))
                r["matched"][nm_] = d
        run[cfg] = r
    # ---- E4 leave-one-legitimate-source-out (CatBoost and soft vote; full and host-only)
    rL = random.Random(seed); t1 = build("T1", seed)
    ph_tr = capped([it[0] for it, l in t1 if l == 1], rL, 10000); odns = [it[0] for it, l in t1 if l == 0]
    pools = {"OpenDNS, generated paths": odns, "Sahingoz legitimate": S["pdd_legit"], "FZ-benign": S["fz_good"], "CrUX origins": S["crux_pop"] + S["crux_tail"]}
    run["loso"] = {}
    for held in pools:
        rest = [k for k in pools if k != held]; lg = []
        for k in rest: lg += capped(pools[k], rL, 10000 // len(rest), exclude={i[1] for i in ph_tr})
        its = ph_tr + lg; yy = np.array([1] * len(ph_tr) + [0] * len(lg)); g = np.array([i[1] for i in its]); dom = set(g)
        tl = capped(pools[held], random.Random(seed + 100), 3000, exclude=dom)
        tp = {"OpenPhish": capped(S["op_feed"], random.Random(seed + 200), 3000, exclude=dom), "Sahingoz phishing": capped(S["pdd_phish"], random.Random(seed + 200), 3000, exclude=dom)}
        for view in ("full", "host-only"):
            V = (lambda it: it[2]) if view == "full" else hostonly
            cf, vf, _ = pair(np.stack([V(i) for i in its]), yy, g, seed)
            Zl = np.stack([V(i) for i in tl]); Zp = {k: np.stack([V(i) for i in v]) for k, v in tp.items()}
            res = {}
            for mk, f_ in (("CatBoost", cf), ("Soft vote", vf)):
                pl = f_(Zl); pp = {k: f_(z) for k, z in Zp.items()}
                ys_ = np.array([0] * len(pl) + [1] * sum(len(v) for v in pp.values())); sc_ = np.concatenate([pl] + list(pp.values()))
                res[mk] = {"FPR held-out": float((pl >= .5).mean()), "TPR OpenPhish": float((pp["OpenPhish"] >= .5).mean()),
                           "TPR Sahingoz": float((pp["Sahingoz phishing"] >= .5).mean()), "AUC": float(roc_auc_score(ys_, sc_))}
            run["loso"][f"{held}|{view}"] = res
    # ---- E5 chronological split, path-neutral construction rebuilt from OpenPhish paths
    early = [u for u, d in OPH.items() if d < "2025-07-01"]; allm = [u for u, d in OPH.items() if d <= "2026-11-30"]
    quarters = collections.defaultdict(list)
    for u, d in OPH.items():
        if "2025-07-01" <= d <= "2026-11-30": quarters[f"{d[:4]}-Q{(int(d[5:7]) - 1) // 3 + 1}"].append(u)
    run["chronological"] = {}; models = {}
    for nm_, feed in (("chronological", early), ("time-mixed", allm)):
        data = pathneutral_from(feed, seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
        X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed)
        c3, x3 = fit_pair(X[tr], y[tr], X[va], y[va], seed)
        fc = (lambda c: (lambda Z: c.predict_proba(Z)[:, 1]))(c3); fv = (lambda c, x: (lambda Z: (c.predict_proba(Z)[:, 1] + x.predict_proba(Z)[:, 1]) / 2))(c3, x3)
        models[nm_] = (fc, fv, set(groups))
        run["chronological"][nm_] = {"n_train": int(len(tr)), "in_dist_auc": float(roc_auc_score(y[te], fc(X[te]))),
            "legit_test_fpr": {"CatBoost": float((fc(X[te][y[te] == 0]) >= .5).mean()), "Soft vote": float((fv(X[te][y[te] == 0]) >= .5).mean())}, "by_quarter": {}}
    excl = models["chronological"][2] | models["time-mixed"][2]
    for q in sorted(quarters):
        its = capped(quarters[q], random.Random(7000 + seed), 1500, exclude=excl); Z = np.stack([it[2] for it in its])
        for nm_, (fc, fv, _) in models.items():
            run["chronological"][nm_]["by_quarter"][q] = {"n": len(its), "CatBoost": float((fc(Z) >= .5).mean()), "Soft vote": float((fv(Z) >= .5).mean())}
    R["runs"][key] = run; save(R, OUT)
print("done", round(time.time() - t0), flush=True)
