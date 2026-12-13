#!/usr/bin/env python3
"""Recomputes the fusion block for seeds that rev_A.py ran before the trusted-indicator fix (see fusion_block)."""
import os, random
import numpy as np
from rev_common import *                                     # noqa
from pathlib import Path
src = open(Path(__file__).with_name("rev_A.py")).read().split("t0 = time.time()\nfor seed in SEEDS:")[0]
ns = {"__file__": str(Path(__file__).with_name("rev_A.py"))}; exec(compile(src, ns["__file__"], "exec"), ns)
S = ns["S"]
for seed in SEEDS:
    R = load(ns["OUT"], None); run = R["runs"].get(str(seed))
    if run is None or run["fusion"].get("fixed"): continue
    print("fusion fix seed", seed, flush=True)
    data = t1_items(seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
    X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed)
    cat, xg = fit_pair(X[tr], y[tr], X[va], y[va], seed)
    train_dom = set(groups[tr]) | set(groups[va]); rng = random.Random(1000 + seed)
    ext = lambda u, n: capped(u, rng, n, exclude=train_dom)
    sets = [(ext(S["op_feed"], 1000), 1), (ext(S["pdd_phish"], 3000), 1), (ext(S["pdd_legit"], 3000), 0), (ext(S["fz_good"], 3000), 0), (ext(S["crux_pop"], 1000), 0), (ext(S["crux_tail"], 3000), 0)]
    ext_items = sum([v[0] for v in sets], []); ext_y = np.array(sum([[v[1]] * len(v[0]) for v in sets], [])); XE = np.stack([it[2] for it in ext_items])
    f = ns["fusion_block"](seed, items, y, groups, X, tr, va, te, cat, xg, ext_items, ext_y, XE)
    R = load(ns["OUT"], None); R["runs"][str(seed)]["fusion"] = f; save(R, ns["OUT"])
print("done")
