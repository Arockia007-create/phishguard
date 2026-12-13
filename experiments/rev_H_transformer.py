#!/usr/bin/env python3
"""Character transformer trained to convergence: same data, split and early-stopping rule as the CNN
(keep the epoch with the lowest validation loss), stopped after 4 epochs without improvement (at most 60 epochs).
Run:  EXT=/tmp/ds python experiments/rev_H_transformer.py  -> results/rev_H.json (resumable per seed)"""
import random, time
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_nn import train_char
OUT = Path(__file__).resolve().parents[1] / "results" / "rev_H.json"
R = load(OUT, {"seeds": SEEDS, "runs": {}, "rule": "patience 4, max 60 epochs, best validation loss"})
S = load_external(); t0 = time.time()
for seed in SEEDS:
    if str(seed) in R["runs"]: continue
    data = t1_items(seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
    urls = [it[0] for it in items]; tr, va, te = gsplit(groups, y, seed)
    train_dom = set(groups[tr]) | set(groups[va]); rng = random.Random(1000 + seed)
    ext = lambda u, n: capped(u, rng, n, exclude=train_dom)
    sets = [(ext(S["op_feed"], 1000), 1), (ext(S["pdd_phish"], 3000), 1), (ext(S["pdd_legit"], 3000), 0), (ext(S["fz_good"], 3000), 0),
            (ext(S["crux_pop"], 1000), 0), (ext(S["crux_tail"], 3000), 0)]
    eu = sum([[it[0] for it in v] for v, _ in sets], []); ey = np.array(sum([[l] * len(v) for v, l in sets], []))
    ts = time.time()
    (pt, pe), curve = train_char("transformer", [urls[i] for i in tr], y[tr], [urls[i] for i in va], y[va], [[urls[i] for i in te], eu], seed, epochs=60, maxlen=128, patience=4)
    best = int(np.argmin([c["val_loss"] for c in curve])) + 1
    R["runs"][str(seed)] = {"metrics": metrics(y[te], pt), "external_auc": float(roc_auc_score(ey, pe)), "curve": curve,
                            "epochs_run": len(curve), "best_epoch": best, "seconds": time.time() - ts}
    save(R, OUT); print(seed, len(curve), best, round(R["runs"][str(seed)]["metrics"]["f1"], 3), round(time.time() - ts), flush=True)
print("done", round(time.time() - t0), flush=True)
