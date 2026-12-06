#!/usr/bin/env python3
"""Shortcut experiment over all five seeds (XGBoost, 300 trees, no early stopping) and a character-level CNN baseline.
Run next to phishguard.py:  python extra_experiments2.py [cnn]  -> results_extra2.json"""
import json, os, random, re, sys, time
import numpy as np
import phishguard as pg
pg.synth_legit_domain = lambda rng: "google.com"
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

SEEDS = list(range(42, 52))   # ten seeds
DO_CNN = "cnn" in sys.argv

def featurize(urls):
    X, groups, keep = [], [], []
    for i, u in enumerate(urls):
        try:
            p = pg.parse_url(u); X.append(pg.feature_vector(pg.url_features(p))); groups.append(p["registered"]); keep.append(i)
        except Exception:
            pass
    return np.array(X, dtype=np.float32), np.array(groups), np.array(keep)

def split(groups, y, seed):
    idx = np.arange(len(y))
    tr, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=seed).split(idx, y, groups))
    t2, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(tr, y[tr], groups[tr]))
    return tr[t2], tr[va], te

def new_xgb(seed): return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, tree_method="hist", eval_metric="logloss", n_jobs=-1, random_state=seed)

def m(y, p):
    pred = p >= .5; tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred), "f1": f1_score(y, pred), "auc": roc_auc_score(y, p), "fpr": fp / max(fp + tn, 1)}

# ---- character-level CNN (URLNet-style, characters only) -------------------------------------------------------------
def cnn_fit_predict(tr_urls, ytr, va_urls, yva, te_urls, seed, epochs=6, maxlen=200):
    import torch, torch.nn as nn
    torch.manual_seed(seed); torch.set_num_threads(2)
    enc = lambda u: [min(ord(c), 127) if ord(c) < 128 else 1 for c in u[:maxlen]] + [0] * max(0, maxlen - len(u))
    T = lambda L: torch.tensor([enc(u) for u in L], dtype=torch.long)
    Xt, Xv, Xe = T(tr_urls), T(va_urls), T(te_urls); yt = torch.tensor(ytr, dtype=torch.float32)
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); s.e = nn.Embedding(128, 32, padding_idx=0)
            s.c = nn.ModuleList([nn.Conv1d(32, 64, k) for k in (3, 5, 7)]); s.d = nn.Dropout(0.3); s.o = nn.Linear(192, 1)
        def forward(s, x):
            h = s.e(x).transpose(1, 2); h = torch.cat([torch.relu(c(h)).max(2).values for c in s.c], 1); return s.o(s.d(h)).squeeze(1)
    net = Net(); opt = torch.optim.Adam(net.parameters(), 2e-3); lossf = nn.BCEWithLogitsLoss(); best, best_state = 1e9, None
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]; opt.zero_grad(); l = lossf(net(Xt[b]), yt[b]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xv), torch.tensor(yva, dtype=torch.float32)).item()
        if vl < best: best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): return torch.sigmoid(net(Xe)).numpy()

R = {"seeds": SEEDS, "shortcut": {}, "cnn": {}}
if os.path.exists("results_extra2.json"): R = json.load(open("results_extra2.json"))
for seed in SEEDS:
    print("seed", seed, flush=True)
    df = pg.build_dataset(per_class=10000, seed=seed)
    urls = df.url.tolist(); y_all = df.label.values
    X, groups, keep = featurize(urls); y = y_all[keep]; urls = [urls[i] for i in keep]
    tr, va, te = split(groups, y, seed); yte = y[te]
    if str(seed) not in R["shortcut"]:
        rng2 = random.Random(seed)
        lines = [l for l in pg._read_lines(pg.CACHE / "phishing-links-ACTIVE.txt") if l.lower().startswith(("http://", "https://")) and len(l) <= 2000]
        rng2.shuffle(lines); cnt = {}; naive_ph = []
        for l in lines:
            try: p_ = pg.parse_url(l)
            except ValueError: continue
            if cnt.get(p_["registered"], 0) >= 12: continue
            cnt[p_["registered"]] = cnt.get(p_["registered"], 0) + 1; naive_ph.append(l)
            if len(naive_ph) >= 10000: break
        doms = [d for d in pg._read_lines(pg.CACHE / "opendns-top-domains.txt") if re.fullmatch(r"[a-z0-9.\-]+\.[a-z]{2,}", d)]
        nurls = naive_ph + ["https://" + d for d in doms[:10000]]; ny = np.array([1] * len(naive_ph) + [0] * 10000)
        NX, ng, nk = featurize(nurls); ny = ny[nk]
        te_groups = set(groups[te]); mte = np.array([g in te_groups for g in ng])
        m_n = new_xgb(seed).fit(NX[~mte], ny[~mte])
        mtr = np.array([g not in te_groups for g in groups]); m_p = new_xgb(seed).fit(X[mtr], y[mtr])
        out = {}
        for nm, mdl in (("naive", m_n), ("neutral", m_p)):
            out[nm] = {"on_naive": m(ny[mte], mdl.predict_proba(NX[mte])[:, 1]), "on_neutral": m(yte, mdl.predict_proba(X[te])[:, 1])}
        R["shortcut"][str(seed)] = out
        json.dump(R, open("results_extra2.json", "w"), indent=1, default=float)
    if DO_CNN and str(seed) not in R["cnn"]:
        t0 = time.time()
        p = cnn_fit_predict([urls[i] for i in tr], y[tr], [urls[i] for i in va], y[va], [urls[i] for i in te], seed)
        R["cnn"][str(seed)] = {**m(yte, p), "seconds": time.time() - t0}
        json.dump(R, open("results_extra2.json", "w"), indent=1, default=float)
print("done")
