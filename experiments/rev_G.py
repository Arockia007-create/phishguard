#!/usr/bin/env python3
"""Third-round revision experiments on T1 with CatBoost, the deployed model (ten seeds).
  G1  construction shortcut (naive vs path-neutral training) with CatBoost, on naive, path-neutral and natural tests
  G2  hand-made lists: list-based features removed / lists derived from independent data (CatBoost)
  G3  trusted-domain discount on phishing hosted on popular domains (CatBoost; earlier list and released brand-only list)
  G4  group-wise deletion against size-matched random feature sets, and with groups ranked by mean |phi| per feature
Run:  EXT=/tmp/ds python experiments/rev_G.py  -> results/rev_G.json (resumable per seed)"""
import random, re, time
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_common import pg, H
from catboost import Pool

OUT = Path(__file__).resolve().parents[1] / "results" / "rev_G.json"
R = load(OUT, {"seeds": SEEDS, "runs": {}})
S = load_external(); OPH = S["op_hist"]; LINES = pdb_lines()
OPENDNS = [d for d in pg._read_lines(pg.CACHE / "opendns-top-domains.txt") if re.fullmatch(r"[a-z0-9.\-]+\.[a-z]{2,}", d)]
DL = json.load(open(Path(__file__).resolve().parents[1] / "results" / "rev_A.json"))["derived_lists"]
GROUPS = {
    "Length and counts": ["url_len", "host_len", "path_len", "query_len", "n_dots_host", "n_hyphens_host", "n_digits_host", "n_digits_url",
                          "n_at", "n_slashes", "n_qmarks", "n_equals", "n_amps", "n_percent", "n_underscores", "double_slash_path"],
    "Host structure": ["n_subdomains", "has_ip", "has_port", "punycode", "tld_abused", "tld_len", "shortener", "hosting_platform"],
    "Randomness and ratios": ["host_entropy", "path_entropy", "digit_ratio", "special_ratio"],
    "Keywords and tokens": ["kw_host", "kw_path", "longest_host_token", "avg_host_token"],
    "Path and file type": ["n_path_segments", "path_script_ext", "path_risky_ext"],
    "Typosquatting and brand": list(pg.TYPO_FEATURES)}
GIDX = [[H.index(f) for f in v] for v in GROUPS.values()]
LIST_FEATS = ["tld_abused", "shortener", "hosting_platform", "kw_host", "kw_path"]

def refeaturize(items, tlds, platforms, keywords):
    keep = (pg.ABUSED_TLDS, pg.HOSTING_PLATFORMS, pg.SUSPICIOUS_KEYWORDS)
    try:
        pg.ABUSED_TLDS, pg.HOSTING_PLATFORMS, pg.SUSPICIOUS_KEYWORDS = set(tlds), set(platforms), list(keywords)
        return np.stack([np.array(pg.feature_vector(pg.url_features(it[3], it[4])), dtype=np.float32) for it in items])
    finally:
        pg.ABUSED_TLDS, pg.HOSTING_PLATFORMS, pg.SUSPICIOUS_KEYWORDS = keep

def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

t0 = time.time()
for seed in SEEDS:
    key = str(seed)
    if key in R["runs"]: continue
    print(f"=== seed {seed} ({time.time() - t0:.0f}s)", flush=True)
    data = t1_items(seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
    X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed); run = {}
    cat = new_cat(seed).fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
    pc = lambda Z: cat.predict_proba(Z)[:, 1]
    run["base"] = metrics(y[te], pc(X[te]))
    # ---- G1 construction shortcut with CatBoost (same construction as rev_B B4; fixed 700 iterations, no early stopping)
    rng3 = random.Random(seed); lines = list(LINES); rng3.shuffle(lines); cnt = {}; naive_ph = []
    for l in lines:
        it = parse_one(l)
        if it is None or cnt.get(it[1], 0) >= 12: continue
        cnt[it[1]] = cnt.get(it[1], 0) + 1; naive_ph.append(it)
        if len(naive_ph) >= N: break
    naive_lg = parse_all(["https://" + d for d in OPENDNS[:N]])
    NI = naive_ph + naive_lg; ny = np.array([1] * len(naive_ph) + [0] * len(naive_lg)); NX = np.stack([it[2] for it in NI])
    ng = np.array([it[1] for it in NI]); te_dom = set(groups[te]); mte = np.array([g in te_dom for g in ng])
    keep_n = np.array([g not in te_dom for g in groups])
    fix = lambda: CatBoostClassifier(iterations=700, depth=6, learning_rate=0.08, random_seed=seed, verbose=0, thread_count=2)
    m_naive = fix().fit(NX[~mte], ny[~mte]); m_neutral = fix().fit(X[keep_n], y[keep_n])
    all_train = set(ng[~mte]) | set(groups[keep_n])
    nat_ph = [it for it, l in zip(NI, ny) if l == 1 and it[1] in te_dom]
    nat_lg = capped(S["pdd_legit"], random.Random(2000 + seed), len(nat_ph), exclude=all_train)
    nat_lg2 = capped(S["fz_good"], random.Random(3000 + seed), len(nat_ph), exclude=all_train)
    sc = {}
    for nm, mdl in (("naive", m_naive), ("path-neutral", m_neutral)):
        sc[nm] = {"on_naive": metrics(ny[mte], mdl.predict_proba(NX[mte])[:, 1]), "on_neutral": metrics(y[te], mdl.predict_proba(X[te])[:, 1])}
        for tname, lg in (("Sahingoz legitimate", nat_lg), ("Malicious-URL corpus legitimate", nat_lg2)):
            Zt = np.stack([it[2] for it in nat_ph + lg]); yt = np.array([1] * len(nat_ph) + [0] * len(lg))
            sc[nm][tname] = metrics(yt, mdl.predict_proba(Zt)[:, 1]); sc[nm][tname]["n"] = len(yt)
    sc["n_naive_test"] = int(mte.sum()); run["shortcut"] = sc
    # ---- G2 hand-made lists
    keep = [i for i in range(len(H)) if H[i] not in LIST_FEATS]
    c2 = new_cat(seed).fit(X[tr][:, keep], y[tr], eval_set=(X[va][:, keep], y[va]), use_best_model=True)
    run["lists_removed"] = metrics(y[te], c2.predict_proba(X[te][:, keep])[:, 1])
    XD = refeaturize(items, DL["tlds"], DL["platforms"], DL["keywords"])
    c2 = new_cat(seed).fit(XD[tr], y[tr], eval_set=(XD[va], y[va]), use_best_model=True)
    run["lists_derived"] = metrics(y[te], c2.predict_proba(XD[te])[:, 1])
    # ---- G3 trusted-domain discount on phishing hosted on popular domains (CatBoost)
    earlier = set(OPENDNS[:10000]) | set(pg.BRAND_DOMAINS); released = set(pg.BRAND_DOMAINS)
    pool = list(set(LINES[::3]) | set(OPH)); rng2 = random.Random(7 + seed); rng2.shuffle(pool); hit = []
    for u in pool:
        try: reg = pg.parse_url(u)["registered"]
        except Exception: continue
        if reg in earlier:
            it = parse_one(u)
            if it is not None and not it[5]["hosting_platform"] and not it[5]["shortener"]: hit.append(it)
        if len(hit) >= 2000: break
    Z = np.stack([it[2] for it in hit]); p = pc(Z)
    pts = [[s["points"] for s in pg.typo_signals(it[3], it[4])] for it in hit]
    def band(trusted):
        Rr = np.array([pg.combine_score(float(a), q, t, False)[0] for a, q, t in zip(p, pts, trusted)])
        return {"R>60": float((Rr > 60).mean()), "R>30": float((Rr > 30).mean())}
    run["trusted_compromised"] = {"n": len(hit), "n_domains": len({it[1] for it in hit}), "p>=0.5": float((p >= .5).mean()),
                                  "earlier list": band([True] * len(hit)), "released list": band([it[1] in released for it in hit]),
                                  "no discount": band([False] * len(hit)), "share_brand": float(np.mean([it[1] in released for it in hit]))}
    # ---- G4 group deletion against size-matched random feature sets
    sel = te[:1000]; Xs = X[sel]; bg = X[tr]
    sh_ = cat.get_feature_importance(Pool(Xs), type="ShapValues")[:, :-1]
    lo = lambda Zz: logit(cat.predict_proba(Zz)[:, 1])
    base = lo(Xs); sign = np.where(base >= 0, 1.0, -1.0); B = bg[np.random.RandomState(0).randint(0, len(bg), 16)]
    def delete(colsets):
        Xr = np.repeat(Xs[:, None, :], len(B), 1).copy()
        for i, cols in enumerate(colsets):
            cols = np.asarray(cols, int); Xr[i][:, cols] = B[:, cols]
        l2 = lo(Xr.reshape(-1, Xs.shape[1])).reshape(len(Xs), len(B)).mean(1); return sign * (base - l2)
    gsum = np.stack([np.abs(sh_[:, gi]).sum(1) for gi in GIDX], 1); gmean = np.stack([np.abs(sh_[:, gi]).mean(1) for gi in GIDX], 1)
    rr = np.random.RandomState(seed); out = {}
    for k in (1, 2):
        og = np.argsort(-gsum, 1)[:, :k]; om = np.argsort(-gmean, 1)[:, :k]
        cs_sum = [sum((GIDX[g] for g in row), []) for row in og]; cs_mean = [sum((GIDX[g] for g in row), []) for row in om]
        rnd_sum = [rr.choice(len(H), len(c), replace=False) for c in cs_sum]; rnd_mean = [rr.choice(len(H), len(c), replace=False) for c in cs_mean]
        orand = np.argsort(rr.rand(*gsum.shape), 1)[:, :k]; cs_rg = [sum((GIDX[g] for g in row), []) for row in orand]
        d_sum, d_rs, d_mean, d_rm, d_rg = delete(cs_sum), delete(rnd_sum), delete(cs_mean), delete(rnd_mean), delete(cs_rg)
        out[str(k)] = {"summed |phi| order": float(d_sum.mean()), "random features, same size": float(d_rs.mean()),
                       "mean |phi| order": float(d_mean.mean()), "random features, same size (mean order)": float(d_rm.mean()),
                       "random group": float(d_rg.mean()), "mean_size_sum": float(np.mean([len(c) for c in cs_sum])),
                       "mean_size_mean": float(np.mean([len(c) for c in cs_mean])),
                       "paired_diff_sum": float((d_sum - d_rs).mean()), "paired_diff_mean": float((d_mean - d_rm).mean()),
                       "share_sum_beats_random": float((d_sum > d_rs).mean()), "share_mean_beats_random": float((d_mean > d_rm).mean())}
    out["top_group_mean_order"] = {g: float((np.argmax(gmean, 1) == j).mean()) for j, g in enumerate(GROUPS)}
    run["group_deletion"] = out
    R["runs"][key] = run; save(R, OUT)
print("done", round(time.time() - t0), flush=True)
