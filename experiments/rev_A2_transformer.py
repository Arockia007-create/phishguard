#!/usr/bin/env python3
"""Character transformer for the seeds that rev_A.py ran with SKIP_TRANSFORMER=1 (same data, split and sets)."""
import os, random, time
os.environ["SKIP_TRANSFORMER"] = "1"
import numpy as np
from rev_common import *                                     # noqa
import importlib.util, sys
spec = importlib.util.spec_from_file_location("revA_defs", Path(__file__).with_name("rev_A.py"))
src = open(spec.origin).read().split("t0 = time.time()\nfor seed in SEEDS:")[0]   # definitions only
ns = {"__file__": spec.origin}; exec(compile(src, spec.origin, "exec"), ns)
R = load(ns["OUT"], None); S = ns["S"]
for seed in SEEDS:
    run = R["runs"].get(str(seed))
    if run is None or "transformer" in run: continue
    print("transformer seed", seed, flush=True)
    data = t1_items(seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
    urls = [it[0] for it in items]; tr, va, te = gsplit(groups, y, seed)
    train_dom = set(groups[tr]) | set(groups[va]); rng = random.Random(1000 + seed)
    ext = lambda u, n: capped(u, rng, n, exclude=train_dom)
    sets = [(ext(S["op_feed"], 1000), 1), (ext(S["pdd_phish"], 3000), 1), (ext(S["pdd_legit"], 3000), 0), (ext(S["fz_good"], 3000), 0), (ext(S["crux_pop"], 1000), 0), (ext(S["crux_tail"], 3000), 0)]
    ext_items = sum([v[0] for v in sets], []); ext_y = np.array(sum([[v[1]] * len(v[0]) for v in sets], []))
    (pt, pe), curve = ns["train_char"]("transformer", [urls[i] for i in tr], y[tr], [urls[i] for i in va], y[va], [[urls[i] for i in te], [it[0] for it in ext_items]], seed, epochs=8, maxlen=128)
    run["transformer"] = metrics(y[te], pt); run["transformer_curve"] = curve; run["transformer_external_auc"] = float(roc_auc_score(ext_y, pe))
    R2 = load(ns["OUT"], None); R2["runs"][str(seed)].update({k: run[k] for k in ("transformer", "transformer_curve", "transformer_external_auc")}); save(R2, ns["OUT"])
print("done")
