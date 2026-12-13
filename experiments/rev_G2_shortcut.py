#!/usr/bin/env python3
"""Construction shortcut (Table 4) with the main training protocol: CatBoost with early stopping on a grouped validation split.
The path-neutral model is the main T1 model (training and validation splits of Table 11); the naive model uses a validation
split of 12.5% of its training registered domains, drawn in the same way.
Run:  EXT=/tmp/ds python experiments/rev_G2_shortcut.py  -> results/rev_G2.json (resumable per seed)"""
import random, re, time
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_common import pg
OUT = Path(__file__).resolve().parents[1] / "results" / "rev_G2.json"
R = load(OUT, {"seeds": SEEDS, "runs": {}})
S = load_external(); LINES = pdb_lines()
OPENDNS = [d for d in pg._read_lines(pg.CACHE / "opendns-top-domains.txt") if re.fullmatch(r"[a-z0-9.\-]+\.[a-z]{2,}", d)]
t0 = time.time()
for seed in SEEDS:
    if str(seed) in R["runs"]: continue
    data = t1_items(seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
    X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed)
    m_neutral = new_cat(seed).fit(X[tr], y[tr], eval_set=(X[va], y[va]), use_best_model=True)
    rng3 = random.Random(seed); lines = list(LINES); rng3.shuffle(lines); cnt = {}; naive_ph = []
    for l in lines:
        it = parse_one(l)
        if it is None or cnt.get(it[1], 0) >= 12: continue
        cnt[it[1]] = cnt.get(it[1], 0) + 1; naive_ph.append(it)
        if len(naive_ph) >= N: break
    naive_lg = parse_all(["https://" + d for d in OPENDNS[:N]])
    NI = naive_ph + naive_lg; ny = np.array([1] * len(naive_ph) + [0] * len(naive_lg)); NX = np.stack([it[2] for it in NI])
    ng = np.array([it[1] for it in NI]); te_dom = set(groups[te]); mte = np.array([g in te_dom for g in ng])
    idx = np.where(~mte)[0]
    a, b = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(idx, ny[idx], ng[idx]))
    ntr, nva = idx[a], idx[b]
    m_naive = new_cat(seed).fit(NX[ntr], ny[ntr], eval_set=(NX[nva], ny[nva]), use_best_model=True)
    all_train = set(ng[~mte]) | set(groups[tr]) | set(groups[va])
    nat_ph = [it for it, l in zip(NI, ny) if l == 1 and it[1] in te_dom]
    nat_lg = capped(S["pdd_legit"], random.Random(2000 + seed), len(nat_ph), exclude=all_train)
    nat_lg2 = capped(S["fz_good"], random.Random(3000 + seed), len(nat_ph), exclude=all_train)
    sc = {}
    for nm, mdl in (("naive", m_naive), ("path-neutral", m_neutral)):
        sc[nm] = {"on_naive": metrics(ny[mte], mdl.predict_proba(NX[mte])[:, 1]), "on_neutral": metrics(y[te], mdl.predict_proba(X[te])[:, 1]),
                  "best_iter": int(mdl.get_best_iteration())}
        for tname, lg in (("Sahingoz legitimate", nat_lg), ("Malicious-URL corpus legitimate", nat_lg2)):
            Zt = np.stack([it[2] for it in nat_ph + lg]); yt = np.array([1] * len(nat_ph) + [0] * len(lg))
            sc[nm][tname] = metrics(yt, mdl.predict_proba(Zt)[:, 1]); sc[nm][tname]["n"] = len(yt)
    sc["n_naive_test"] = int(mte.sum()); sc["n_naive_train"] = int(len(ntr)); sc["n_naive_val"] = int(len(nva))
    R["runs"][str(seed)] = {"shortcut": sc}; save(R, OUT); print(seed, round(time.time() - t0), flush=True)
print("done", round(time.time() - t0), flush=True)
