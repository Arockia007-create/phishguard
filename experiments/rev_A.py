#!/usr/bin/env python3
"""Major-revision experiments on the path-neutral configuration T1 (ten seeds).
  A1  baseline re-run (CatBoost, XGBoost, soft vote) with training/validation loss curves
  A2  leave-one-group-out ablation of all six feature groups (soft vote and CatBoost)
  A3  provenance check of the hand-made lists: (a) list-based features removed, (b) lists replaced by lists derived only
      from data that is independent of every training and test feed (OpenPhish before July 2025 vs. CrUX ranks 10,001-499,999)
  A4  cross-fitted (out-of-fold) learned fusion and isotonic calibration vs. fitting on the early-stopping split
  A5  per-item ablation of the offline evidence points and sensitivity of the weights, the cap and kappa
  A6  character-level transformer trained from scratch (and the CNN on seed 42 for curves and ROC)
  A7  faithfulness of the explanations (deletion test) and agreement of single-model vs. averaged attributions
Run:  EXT=/tmp/ds python experiments/rev_A.py  -> results/rev_A.json (resumable per seed)"""
import collections, math, os, random, sys, time
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_common import pg, H
from catboost import Pool
import xgboost as xgb_lib
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

OUT = Path(__file__).resolve().parents[1] / "results" / "rev_A.json"
R = load(OUT, {"seeds": SEEDS, "runs": {}})
S = load_external()

GROUPS = {
    "Length and counts": ["url_len", "host_len", "path_len", "query_len", "n_dots_host", "n_hyphens_host", "n_digits_host", "n_digits_url",
                          "n_at", "n_slashes", "n_qmarks", "n_equals", "n_amps", "n_percent", "n_underscores", "double_slash_path"],
    "Host structure": ["n_subdomains", "has_ip", "has_port", "punycode", "tld_abused", "tld_len", "shortener", "hosting_platform"],
    "Randomness and ratios": ["host_entropy", "path_entropy", "digit_ratio", "special_ratio"],
    "Keywords and tokens": ["kw_host", "kw_path", "longest_host_token", "avg_host_token"],
    "Path and file type": ["n_path_segments", "path_script_ext", "path_risky_ext"],
    "Typosquatting and brand": list(pg.TYPO_FEATURES),
}
assert sorted(sum(GROUPS.values(), [])) == sorted(H)
LIST_FEATS = ["tld_abused", "shortener", "hosting_platform", "kw_host", "kw_path"]
idx = lambda names: [H.index(n) for n in names]

# ---------------- A3(b): lists derived from independent data (computed once) ----------------
def derived_lists():
    early = [u for u, d in S["op_hist"].items() if d < "2025-07-01"]
    mid = []
    import gzip, csv
    for r in csv.reader(gzip.open(f"{EXT}/crux.csv.gz", "rt")):
        if r[0] != "origin" and 10000 < int(r[1]) < 500000:
            mid.append(r[0])
    def nocache(urls):
        out = []
        for u in urls:
            try:
                p = pg.parse_url(u); out.append((u, p["registered"], None, p))
            except Exception:
                pass
        return out
    ph = nocache(random.Random(0).sample(early, min(len(early), 80000))); lg = nocache(random.Random(0).sample(mid, min(len(mid), 80000)))
    def tld(it): return it[3]["suffix"].split(".")[-1] if it[3]["suffix"] else ""
    ph_d = {}; lg_d = {}
    for it in ph: ph_d[it[1]] = tld(it)
    for it in lg: lg_d[it[1]] = tld(it)
    cp = collections.Counter(ph_d.values()); cl = collections.Counter(lg_d.values())
    npd, nld = len(ph_d), len(lg_d)
    lift = {t: (cp[t] / npd + 1e-4) / (cl[t] / nld + 1e-4) for t in cp if cp[t] >= 20}
    tlds = set(sorted(lift, key=lambda t: -lift[t])[:37])
    hosts = collections.defaultdict(set)
    for it in ph:
        hosts[it[1]].add(it[3]["host"])
    platforms = {d for d, hs in hosts.items() if len(hs) >= 25}
    tok_p = collections.Counter(); tok_l = collections.Counter()
    for it in ph:
        tok_p.update({t for t in re.split(r"[^a-z]+", it[3]["host"].lower()) if len(t) >= 4})
    for it in lg:
        tok_l.update({t for t in re.split(r"[^a-z]+", it[3]["host"].lower()) if len(t) >= 4})
    kl = {t: (tok_p[t] / len(ph) + 1e-5) / (tok_l[t] / len(lg) + 1e-5) for t in tok_p if tok_p[t] >= 50}
    kws = sorted(kl, key=lambda t: -kl[t])[:37]
    return {"tlds": sorted(tlds), "platforms": sorted(platforms), "keywords": kws, "n_phish_urls": len(ph), "n_crux_mid": len(lg),
            "overlap_tlds": len(tlds & set(pg.ABUSED_TLDS)), "overlap_platforms": len(platforms & set(pg.HOSTING_PLATFORMS)),
            "overlap_keywords": len(set(kws) & set(pg.SUSPICIOUS_KEYWORDS))}

if "derived_lists" not in R:
    print("deriving independent lists", flush=True)
    R["derived_lists"] = derived_lists(); save(R, OUT)
DL = R["derived_lists"]

def refeaturize(items, tlds=None, platforms=None, keywords=None):
    keep = (pg.ABUSED_TLDS, pg.HOSTING_PLATFORMS, pg.SUSPICIOUS_KEYWORDS)
    try:
        if tlds is not None: pg.ABUSED_TLDS = set(tlds)
        if platforms is not None: pg.HOSTING_PLATFORMS = set(platforms)
        if keywords is not None: pg.SUSPICIOUS_KEYWORDS = list(keywords)
        return np.stack([np.array(pg.feature_vector(pg.url_features(it[3], it[4])), dtype=np.float32) for it in items])
    finally:
        pg.ABUSED_TLDS, pg.HOSTING_PLATFORMS, pg.SUSPICIOUS_KEYWORDS = keep

# ---------------- evidence items of the offline decision layer ----------------
W0 = {"homoglyph": 30, "close_typo": 28, "brand_in_sub": 28, "brand_in_label": 18, "same_label_other_tld": 10, "brand_in_path": 8,
      "hosting": 6, "shortener": 8}
def items_of(it):
    u, reg, x, p, t, f = it; k = []
    if not t["is_brand"]:
        for name in ("homoglyph", "close_typo", "brand_in_sub", "brand_in_label", "same_label_other_tld"):
            if t[name]:
                k.append(name); break
        if t["brand_in_path"] and not t["brand_in_sub"] and not t["brand_in_label"]:
            k.append("brand_in_path")
    if f["hosting_platform"]: k.append("hosting")
    if f["shortener"]: k.append("shortener")
    return k

def eq(pbar, kinds, trusted, W=W0, cap=55, kt=0.35, override=25, drop=(), no_trust=False):
    out = np.empty(len(pbar))
    for i, (pb, ks, tr) in enumerate(zip(pbar, kinds, trusted)):
        ev = min(sum(W[k] for k in ks if k not in drop), cap)
        kap = kt if (tr and not no_trust and ev < override) else 1.0
        out[i] = max(0.0, min(100.0, kap * (100 * pb + ev)))
    return out / 100

def eval_score(y, s, thr_hi=0.6, thr_mid=0.3):
    return {"auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s)),
            "tpr_hi": float((s > thr_hi)[y == 1].mean()), "fpr_hi": float((s > thr_hi)[y == 0].mean()),
            "tpr_mid": float((s > thr_mid)[y == 1].mean()), "fpr_mid": float((s > thr_mid)[y == 0].mean())}

def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

# ---------------- character transformer (trained from scratch) and CNN ----------------
def enc_batch(urls, maxlen):
    import torch
    a = np.zeros((len(urls), maxlen), dtype=np.int64)
    for i, u in enumerate(urls):
        c = [min(ord(ch), 127) if ord(ch) < 128 else 1 for ch in u[:maxlen]]
        a[i, :len(c)] = c
    return torch.tensor(a)

def train_char(kind, tr_urls, ytr, va_urls, yva, te_list, seed, epochs, maxlen):
    import torch, torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    Xt, Xv = enc_batch(tr_urls, maxlen), enc_batch(va_urls, maxlen); yt = torch.tensor(ytr, dtype=torch.float32); yv = torch.tensor(yva, dtype=torch.float32)
    if kind == "cnn":
        class Net(nn.Module):
            def __init__(s):
                super().__init__(); s.e = nn.Embedding(128, 32, padding_idx=0)
                s.c = nn.ModuleList([nn.Conv1d(32, 64, k) for k in (3, 5, 7)]); s.d = nn.Dropout(0.3); s.o = nn.Linear(192, 1)
            def forward(s, x):
                h = s.e(x).transpose(1, 2); h = torch.cat([torch.relu(c(h)).max(2).values for c in s.c], 1); return s.o(s.d(h)).squeeze(1)
        lr = 2e-3
    else:
        class Net(nn.Module):
            def __init__(s, d=64):
                super().__init__(); s.e = nn.Embedding(128, d, padding_idx=0); s.pos = nn.Parameter(torch.zeros(1, maxlen, d))
                layer = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True)
                s.enc = nn.TransformerEncoder(layer, 2); s.d = nn.Dropout(0.1); s.o = nn.Linear(d, 1)
            def forward(s, x):
                m = x == 0; h = s.enc(s.e(x) + s.pos, src_key_padding_mask=m)
                h = h.masked_fill(m.unsqueeze(-1), 0).sum(1) / (~m).sum(1, keepdim=True).clamp(min=1)
                return s.o(s.d(h)).squeeze(1)
        lr = 1e-3
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr); lossf = nn.BCEWithLogitsLoss(); best, best_state = 1e9, None; curve = []
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt)); tl = 0.0
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]; opt.zero_grad(); l = lossf(net(Xt[b]), yt[b]); l.backward(); opt.step(); tl += l.item() * len(b)
        net.eval()
        with torch.no_grad():
            vl = float(np.mean([lossf(net(Xv[i:i + 512]), yv[i:i + 512]).item() * len(Xv[i:i + 512]) for i in range(0, len(Xv), 512)]) * math.ceil(len(Xv) / 512) / len(Xv))
        curve.append({"epoch": ep + 1, "train_loss": tl / len(Xt), "val_loss": vl})
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval(); outs = []
    with torch.no_grad():
        for urls in te_list:
            Z = enc_batch(urls, maxlen); outs.append(np.concatenate([torch.sigmoid(net(Z[i:i + 512])).numpy() for i in range(0, len(Z), 512)]) if len(urls) else np.array([]))
    return outs, curve

# ---------------- explanations: faithfulness (deletion) ----------------
def shap_cat(m, X): return m.get_feature_importance(Pool(X), type="ShapValues")[:, :-1]
def shap_xgb(m, X): return m.get_booster().predict(xgb_lib.DMatrix(X), pred_contribs=True)[:, :-1]

def deletion(predict_logodds, X, order, bg, ks=(1, 2, 3, 5, 10)):
    """mean decrease of the log-odds of the predicted class after replacing the k highest-ranked features of each
    URL by values from random training rows (marginal removal, 16 background draws)."""
    base = predict_logodds(X); sign = np.where(base >= 0, 1.0, -1.0); out = {}
    rng = np.random.RandomState(0); B = bg[rng.randint(0, len(bg), 16)]
    for k in ks:
        Xr = np.repeat(X[:, None, :], len(B), 1).copy()
        top = order[:, :k]
        for j in range(k):
            col = top[:, j]
            Xr[np.arange(len(X)), :, col] = B[:, col].T
        lo = predict_logodds(Xr.reshape(-1, X.shape[1])).reshape(len(X), len(B)).mean(1)
        out[k] = float(np.mean(sign * (base - lo)))
    return out

def fusion_block(seed, items, y, groups, X, tr, va, te, cat, xg, ext_items, ext_y, XE):
    """Cross-fitted fusion. The trusted-domain indicator of a row is defined relative to the training data of the model
    that scored it: for out-of-fold rows only brand domains can be trusted (their own domains were held out), exactly as
    for validation and test rows of the deployed model."""
    trusted_set = set(groups[tr][y[tr] == 0]) | set(pg.BRAND_DOMAINS)
    def trusted_of(its, tset): return np.array([it[1] in tset and not it[5]["hosting_platform"] for it in its])
    KINDS = list(W0)
    def evX(its, tset): return np.array([[int(k in items_of(it)) for k in KINDS] + [int(it[1] in tset and not it[5]["hosting_platform"])] for it in its], float)
    brands = set(pg.BRAND_DOMAINS)
    trva = np.concatenate([tr, va]); oof_c = np.zeros(len(trva)); oof_x = np.zeros(len(trva))
    for f_tr, f_ho in GroupKFold(n_splits=5).split(trva, y[trva], groups[trva]):
        a_idx = trva[f_tr]; ho = trva[f_ho]
        i_tr, i_va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(a_idx, y[a_idx], groups[a_idx]))
        c2, x2 = fit_pair(X[a_idx[i_tr]], y[a_idx[i_tr]], X[a_idx[i_va]], y[a_idx[i_va]], seed)
        oof_c[f_ho] = c2.predict_proba(X[ho])[:, 1]; oof_x[f_ho] = x2.predict_proba(X[ho])[:, 1]
    it_trva = [items[i] for i in trva]
    # a held-out fold's domains are not in its models' training data, so only brand domains can be trusted there
    E_trva = evX(it_trva, brands)
    fus_cf = LogisticRegression(max_iter=2000).fit(np.column_stack([logit(oof_c), logit(oof_x), E_trva]), y[trva])
    R_oof = eq((oof_c + oof_x) / 2, [items_of(it) for it in it_trva], trusted_of(it_trva, brands))
    iso_cf = IsotonicRegression(out_of_bounds="clip").fit(R_oof, y[trva])
    it_va = [items[i] for i in va]; pcv, pxv = cat.predict_proba(X[va])[:, 1], xg.predict_proba(X[va])[:, 1]
    fus_va = LogisticRegression(max_iter=2000).fit(np.column_stack([logit(pcv), logit(pxv), evX(it_va, trusted_set)]), y[va])
    iso_va = IsotonicRegression(out_of_bounds="clip").fit(eq((pcv + pxv) / 2, [items_of(it) for it in it_va], trusted_of(it_va, trusted_set)), y[va])
    out = {}; it_te = [items[i] for i in te]
    for evname, its, yy, Z in (("in-distribution", it_te, y[te], X[te]), ("pooled external", ext_items, ext_y, XE)):
        a, b = cat.predict_proba(Z)[:, 1], xg.predict_proba(Z)[:, 1]; E = evX(its, trusted_set); Fx = np.column_stack([logit(a), logit(b), E])
        Req = eq((a + b) / 2, [items_of(it) for it in its], trusted_of(its, trusted_set))
        d = {}
        for nm, s_ in (("Model only", (a + b) / 2), ("Model only (CatBoost)", a), ("Decision equation", Req), ("Isotonic (early-stopping split)", iso_va.predict(Req)),
                      ("Isotonic (cross-fitted)", iso_cf.predict(Req)), ("Learned fusion (early-stopping split)", fus_va.predict_proba(Fx)[:, 1]),
                      ("Learned fusion (cross-fitted)", fus_cf.predict_proba(Fx)[:, 1])):
            d[nm] = {"auc": float(roc_auc_score(yy, s_)), "ap": float(average_precision_score(yy, s_)), "brier": float(brier_score_loss(yy, s_)), "ece": ece(yy, s_)}
        out[evname] = d
    out["coef_cross_fitted"] = dict(zip(["logit p_Cat", "logit p_XGB"] + KINDS + ["trusted"], fus_cf.coef_[0].tolist()))
    out["fixed"] = True
    return out

t0 = time.time()
for seed in SEEDS:
    key = str(seed)
    if key in R["runs"]:
        continue
    print(f"=== seed {seed}  ({time.time() - t0:.0f}s)", flush=True)
    data = t1_items(seed)
    items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
    X = np.stack([it[2] for it in items]); urls = [it[0] for it in items]
    tr, va, te = gsplit(groups, y, seed)
    run = {"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te))}
    # ---- A1 baseline + loss curves
    cat = new_cat(seed).fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
    xg = new_xgb(seed); xg.fit(X[tr], y[tr], eval_set=[(X[tr], y[tr]), (X[va], y[va])], verbose=False)
    pc, px = cat.predict_proba(X[te])[:, 1], xg.predict_proba(X[te])[:, 1]; pv = (pc + px) / 2
    run["base"] = {"CatBoost": metrics(y[te], pc), "XGBoost": metrics(y[te], px), "Soft vote": metrics(y[te], pv)}
    run["best_iter"] = {"CatBoost": int(cat.get_best_iteration()), "XGBoost": int(xg.best_iteration)}
    if seed == 42:
        ev = cat.get_evals_result(); exr = xg.evals_result()
        run["curves"] = {"CatBoost": {"train": ev["learn"]["Logloss"], "val": ev["validation"]["Logloss"]},
                         "XGBoost": {"train": exr["validation_0"]["logloss"], "val": exr["validation_1"]["logloss"]}}
    # ---- A2 leave-one-group-out
    run["logo"] = {}
    for g, names in GROUPS.items():
        keep = [i for i in range(len(H)) if H[i] not in names]
        c2, x2 = fit_pair(X[tr][:, keep], y[tr], X[va][:, keep], y[va], seed)
        a, b = c2.predict_proba(X[te][:, keep])[:, 1], x2.predict_proba(X[te][:, keep])[:, 1]
        run["logo"][g] = {"Soft vote": metrics(y[te], (a + b) / 2), "CatBoost": metrics(y[te], a)}
    # ---- A3 hand-made lists
    keep = [i for i in range(len(H)) if H[i] not in LIST_FEATS]
    c2, x2 = fit_pair(X[tr][:, keep], y[tr], X[va][:, keep], y[va], seed)
    run["lists_removed"] = metrics(y[te], (c2.predict_proba(X[te][:, keep])[:, 1] + x2.predict_proba(X[te][:, keep])[:, 1]) / 2)
    XD = refeaturize(items, DL["tlds"], DL["platforms"], DL["keywords"])
    c2, x2 = fit_pair(XD[tr], y[tr], XD[va], y[va], seed)
    run["lists_derived"] = metrics(y[te], (c2.predict_proba(XD[te])[:, 1] + x2.predict_proba(XD[te])[:, 1]) / 2)
    ab = X[:, H.index("tld_abused")] == 1
    run["abused_share"] = {"phish_train": float(ab[tr][y[tr] == 1].mean()), "legit_train": float(ab[tr][y[tr] == 0].mean()),
                           "phish_test": float(ab[te][y[te] == 1].mean()), "legit_test": float(ab[te][y[te] == 0].mean()),
                           "legit_test_n": int(ab[te][y[te] == 0].sum())}
    # ---- external sets (domain-disjoint from training) for fusion out of distribution
    train_dom = set(groups[tr]) | set(groups[va]); rng = random.Random(1000 + seed)
    ext = lambda u, n: capped(u, rng, n, exclude=train_dom)
    sets = {"OpenPhish (phish)": (ext(S["op_feed"], 1000), 1), "Sahingoz phishing (phish)": (ext(S["pdd_phish"], 3000), 1),
            "Sahingoz legitimate, real paths": (ext(S["pdd_legit"], 3000), 0), "faizann legitimate, real paths": (ext(S["fz_good"], 3000), 0),
            "CrUX popular, origin": (ext(S["crux_pop"], 1000), 0), "CrUX long tail, origin": (ext(S["crux_tail"], 3000), 0)}
    ext_items = sum([v[0] for v in sets.values()], []); ext_y = np.array(sum([[v[1]] * len(v[0]) for v in sets.values()], []))
    XE = np.stack([it[2] for it in ext_items])
    # ---- A4 cross-fitted fusion
    trusted_set = set(groups[tr][y[tr] == 0]) | set(pg.BRAND_DOMAINS)
    def trusted_of(its): return np.array([it[1] in trusted_set and not it[5]["hosting_platform"] for it in its])
    KINDS = list(W0)
    it_te = [items[i] for i in te]
    run["fusion"] = fusion_block(seed, items, y, groups, X, tr, va, te, cat, xg, ext_items, ext_y, XE)
    # ---- A5 per-item ablation and sensitivity of the offline decision layer (in-distribution and pooled external)
    run["evidence"] = {}
    for evname, its, yy, Z in (("in-distribution", it_te, y[te], X[te]), ("pooled external", ext_items, ext_y, XE)):
        a, b = cat.predict_proba(Z)[:, 1], xg.predict_proba(Z)[:, 1]; pb = (a + b) / 2; K = [items_of(it) for it in its]; T = trusted_of(its)
        d = {"model only": eval_score(yy, pb), "full": eval_score(yy, eq(pb, K, T))}
        d["fires"] = {k: [float(np.mean([k in kk for kk, l in zip(K, yy) if l == 1])), float(np.mean([k in kk for kk, l in zip(K, yy) if l == 0]))] for k in KINDS}
        d["trusted_share"] = [float(T[yy == 1].mean()), float(T[yy == 0].mean())]
        for k in KINDS: d[f"drop {k}"] = eval_score(yy, eq(pb, K, T, drop=(k,)))
        d["drop trusted discount"] = eval_score(yy, eq(pb, K, T, no_trust=True))
        for s_ in (0.5, 1.5, 2.0): d[f"weights x{s_}"] = eval_score(yy, eq(pb, K, T, W={k: v * s_ for k, v in W0.items()}))
        for c_ in (35, 75, 1000): d[f"cap {c_}"] = eval_score(yy, eq(pb, K, T, cap=c_))
        for k_ in (0.2, 0.5, 0.75): d[f"kappa_T {k_}"] = eval_score(yy, eq(pb, K, T, kt=k_))
        for o_ in (15, 35): d[f"override {o_}"] = eval_score(yy, eq(pb, K, T, override=o_))
        run["evidence"][evname] = d
    # ---- A6 character transformer (all seeds); CNN on seed 42 for loss curves and ROC
    tr_u, va_u, te_u = [urls[i] for i in tr], [urls[i] for i in va], [urls[i] for i in te]
    if os.environ.get("SKIP_TRANSFORMER") != "1" or seed == 42:
        (pt, pte_ext), curve = train_char("transformer", tr_u, y[tr], va_u, y[va], [te_u, [it[0] for it in ext_items]], seed, epochs=8, maxlen=128)
        run["transformer"] = metrics(y[te], pt); run["transformer_curve"] = curve
        run["transformer_external_auc"] = float(roc_auc_score(ext_y, pte_ext))
    run["soft_vote_external_auc"] = float(roc_auc_score(ext_y, (cat.predict_proba(XE)[:, 1] + xg.predict_proba(XE)[:, 1]) / 2))
    run["catboost_external_auc"] = float(roc_auc_score(ext_y, cat.predict_proba(XE)[:, 1]))
    if seed == 42:
        (pcnn,), ccurve = train_char("cnn", tr_u, y[tr], va_u, y[va], [te_u], seed, epochs=6, maxlen=200)
        run["cnn_seed42"] = metrics(y[te], pcnn); run["cnn_curve"] = ccurve
        rocs = {}
        for nm, s in (("Soft vote", pv), ("CatBoost", pc), ("XGBoost", px), ("Character CNN", pcnn), ("Character transformer", pt)):
            fpr, tpr, _ = roc_curve(y[te], s); sel = np.unique(np.linspace(0, len(fpr) - 1, 80).astype(int))
            rocs[nm] = {"fpr": fpr[sel].tolist(), "tpr": tpr[sel].tolist(), "auc": float(roc_auc_score(y[te], s))}
        run["roc"] = rocs
    # ---- A7 explanations: faithfulness and agreement (1,000 test URLs per seed)
    sel = te[:1000]; Xs = X[sel]; bg = X[tr]
    sc_, sx_ = shap_cat(cat, Xs), shap_xgb(xg, Xs); sv_ = (sc_ + sx_) / 2
    lo_cat = lambda Z: logit(cat.predict_proba(Z)[:, 1]); lo_vote = lambda Z: logit((cat.predict_proba(Z)[:, 1] + xg.predict_proba(Z)[:, 1]) / 2)
    rnd = np.argsort(np.random.RandomState(seed).rand(*Xs.shape), 1)
    order = lambda s: np.argsort(-np.abs(s), 1)
    run["faithfulness"] = {
        "CatBoost / own SHAP": deletion(lo_cat, Xs, order(sc_), bg), "CatBoost / random": deletion(lo_cat, Xs, rnd, bg),
        "Soft vote / averaged SHAP": deletion(lo_vote, Xs, order(sv_), bg), "Soft vote / random": deletion(lo_vote, Xs, rnd, bg),
        "Soft vote / CatBoost SHAP": deletion(lo_vote, Xs, order(sc_), bg)}
    # reasons above the 0.25 log-odds cut-off
    for cut in (0.1, 0.25, 0.5):
        nr = (np.abs(sc_) > cut).sum(1)
        run.setdefault("reasons", {})[str(cut)] = {"share_with_reason": float((nr > 0).mean()), "mean_n": float(np.minimum(nr, 3).mean())}
    top3 = lambda s: [set(r[:3]) for r in order(s)]
    A, B_, V = top3(sc_), top3(sx_), top3(sv_)
    run["agreement"] = {"cat_xgb_identical_top3": float(np.mean([a == b for a, b in zip(A, B_)])),
                        "cat_vote_identical_top3": float(np.mean([a == b for a, b in zip(A, V)])),
                        "cat_vote_top1": float(np.mean(order(sc_)[:, 0] == order(sv_)[:, 0]))}
    R["runs"][key] = run; save(R, OUT)
print("done", time.time() - t0, flush=True)
