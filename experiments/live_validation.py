#!/usr/bin/env python3
"""Labelled validation of PhishGuard's LIVE evidence layer (DNS, TLS, RDAP domain age, page analysis).
This needs open Internet access, so it must be run on your own machine (it could not be run in the paper's sandbox).

SAFETY: this script contacts LIVE PHISHING SITES (pages are fetched as text only; no scripts are executed, private
addresses are refused). Run it inside a virtual machine or a disposable cloud instance, never on a machine that holds
personal data, and do not open the collected URLs in a browser.

Protocol (please keep it unchanged so the results can go into the paper):
  1. Phishing: today's OpenPhish community feed (fresh URLs are still online; old ones are not).
  2. Legitimate: (a) Chrome UX Report long-tail origins (rank >= 500k), (b) popular origins (rank <= 10k),
     (c) real URLs with paths from the Sahingoz et al. legitimate list.
  3. Every URL is analysed twice: quick (no network) and live; all evidence items are stored.
  4. Repeat on 3 different days (at least a week apart) to obtain a temporal sample: python live_validation.py --day 1|2|3
  5. Then run:  python live_validation.py --analyse   -> live_results.json and a printed summary.

Usage:
  pip install -r requirements (same as phishguard.py)
  python live_validation.py --day 1            (about 1-2 hours for ~1,500 URLs)
  python live_validation.py --analyse
"""
import argparse, csv, gzip, json, random, sys, time, urllib.request
from pathlib import Path
import numpy as np
import phishguard as pg

OUT = Path("live_runs"); OUT.mkdir(exist_ok=True)
SRC = {"openphish": "https://raw.githubusercontent.com/openphish/public_feed/main/feed.txt",
       "crux": "https://raw.githubusercontent.com/zakird/crux-top-lists/main/data/global/current.csv.gz",
       "sahingoz_legit": "https://raw.githubusercontent.com/ebubekirbbr/pdd/master/input/data_legitimate_36400.json"}

def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()

def collect(day, n_phish=500, n_tail=500, n_pop=250, n_paths=250):
    rng = random.Random(day)
    op = [l.strip() for l in get(SRC["openphish"]).decode().splitlines() if l.startswith("http")]
    crux = list(csv.reader(gzip.decompress(get(SRC["crux"])).decode().splitlines()))[1:]
    tail = [r[0] for r in crux if int(r[1]) >= 500000]; pop = [r[0] for r in crux if int(r[1]) <= 10000]
    paths = json.loads(get(SRC["sahingoz_legit"]))
    rng.shuffle(op); rng.shuffle(tail); rng.shuffle(pop); rng.shuffle(paths)
    sample = [(u, 1, "openphish") for u in op[:n_phish]] + [(u, 0, "crux_tail") for u in tail[:n_tail]] + \
             [(u, 0, "crux_popular") for u in pop[:n_pop]] + [(u if u.startswith("http") else "http://" + u, 0, "real_paths") for u in paths[:n_paths]]
    pg.ensure_models(False)
    fn = OUT / f"day{day}_{time.strftime('%Y%m%d')}.jsonl"
    with open(fn, "w") as fh:
        for i, (u, y, src) in enumerate(sample):
            rec = {"url": u, "y": y, "source": src, "time": time.time()}
            try:
                q = pg.assess_url(u, live=False, explain=False)
                t0 = time.perf_counter(); l = pg.assess_url(u, live=True, explain=False); rec["live_ms"] = (time.perf_counter() - t0) * 1000
                rec.update(p=q["ml"]["fused"] if "fused" in q["ml"] else None, quick=q["risk_score"], live=l["risk_score"],
                           classification=l["classification"], reasons=[(x["source"], x.get("points"), x["text"]) for x in l["reasons"]],
                           good=l.get("good_signs", []))
            except Exception as e:
                rec["error"] = repr(e)
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if i % 50 == 0: print(i, len(sample), flush=True)
    print("saved", fn)

def analyse():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, average_precision_score
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    recs = [json.loads(l) for f in sorted(OUT.glob("day*.jsonl")) for l in open(f)]
    recs = [r for r in recs if "error" not in r and r.get("p") is not None]
    y = np.array([r["y"] for r in recs]); out = {"n": len(recs), "n_phish": int(y.sum())}
    groups = ["domain age", "TLS certificate", "DNS", "page analysis", "redirect", "typo-squatting", "domain mismatch", "brand impersonation", "hosting", "URL"]
    F = np.array([[sum((pt or 0) for s, pt, _ in r["reasons"] if s == g) for g in groups] for r in recs], float)
    p = np.array([r["p"] for r in recs]); q = np.array([r["quick"] for r in recs]); L = np.array([r["live"] for r in recs])
    out["auc"] = {"model only": roc_auc_score(y, p), "quick score (offline evidence)": roc_auc_score(y, q), "live score (Eq. 1)": roc_auc_score(y, L)}
    out["ap"] = {"model only": average_precision_score(y, p), "live score (Eq. 1)": average_precision_score(y, L)}
    lg = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    Xf = np.column_stack([lg, F > 0])
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    fu = cross_val_predict(LogisticRegression(max_iter=2000), Xf, y, cv=cv, method="predict_proba")[:, 1]
    out["auc"]["learned fusion (5-fold CV)"] = roc_auc_score(y, fu)
    out["evidence_rates"] = {g: {"phish": float((F[y == 1, k] > 0).mean()), "legit": float((F[y == 0, k] > 0).mean())} for k, g in enumerate(groups)}
    for src in sorted({r["source"] for r in recs}):
        m = np.array([r["source"] == src for r in recs])
        out[f"rate_score_gt60[{src}]"] = float((L[m] > 60).mean())
        out[f"rate_model_gt0.5[{src}]"] = float((p[m] >= .5).mean())
    out["live_ms_median"] = float(np.median([r["live_ms"] for r in recs if "live_ms" in r]))
    json.dump(out, open("live_results.json", "w"), indent=1); print(json.dumps(out, indent=1))

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--day", type=int); a.add_argument("--analyse", action="store_true"); a = a.parse_args()
    if a.analyse: analyse()
    elif a.day: collect(a.day)
    else: print(__doc__)
