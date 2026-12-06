#!/usr/bin/env python3
"""Labelled evaluation of the e-mail branch (reviewer issue 2, e-mail part).
Phishing: Phishing Pot (GitHub rf-peixoto/phishing_pot, real phishing e-mails with full headers, mostly 2022-2026).
Legitimate: SpamAssassin public corpus, easy-ham-1/2 and hard-ham-1 (npm @stdlib/datasets-spam-assassin, 2002 messages).
Because the two corpora come from different decades, header-based indicators (SPF/DKIM/DMARC, Return-Path) are confounded
with era; we therefore also report ablations that use only content, link and URL-model evidence.
Run next to phishguard.py:  EXT=/path python extra_experiments5_email.py  -> results_email.json"""
import glob, json, os, time
import numpy as np
import phishguard as pg
from sklearn.metrics import roc_auc_score, average_precision_score

EXT = os.environ.get("EXT", "/tmp/ds")
pg.ensure_models(False)
phish = sorted(glob.glob(f"{EXT}/phishing_pot/email/*.eml"))
ham = sorted(glob.glob(f"{EXT}/sa/package/data/easy-ham-1/*.txt") + glob.glob(f"{EXT}/sa/package/data/easy-ham-2/*.txt") + glob.glob(f"{EXT}/sa/package/data/hard-ham-1/*.txt"))
print("phish", len(phish), "ham", len(ham), flush=True)
VARIANTS = {"Full e-mail score": None,
            "Without SPF/DKIM/DMARC": {"authentication"},
            "Content, links and URL model only": {"authentication", "sender", "sender domain"},
            "URL model on embedded links only": "ml"}
rows = []; t0 = time.time()
for lab, files in ((1, phish), (0, ham)):
    for i, f in enumerate(files):
        try:
            r = pg.analyze_email(open(f, errors="ignore").read(), live=False)
        except Exception as e:
            continue
        comp = {}
        for x in r["reasons"]:
            comp[x["source"]] = comp.get(x["source"], 0) + (x.get("points") or 0)
        ml = r["ml"]["max_link_risk"]; mlp = 0.5 * ml if ml >= 40 else 0
        rows.append({"y": lab, "score": r["risk_score"], "comp": comp, "ml_part": mlp, "links": r["ml"]["links_checked"],
                     "fired": sorted({x["source"] + ":" + x["text"][:40] for x in r["reasons"] if (x.get("points") or 0) > 0})})
        if i % 2000 == 0: print(lab, i, round(time.time() - t0), flush=True)
y = np.array([r["y"] for r in rows]); out = {"n_phish": int(y.sum()), "n_ham": int((1 - y).sum()), "variants": {}}
for nm, drop in VARIANTS.items():
    if drop is None: s = np.array([r["score"] for r in rows], float)
    elif drop == "ml": s = np.array([min(100, r["ml_part"]) for r in rows], float)
    else: s = np.array([min(100, sum(v for k, v in r["comp"].items() if k not in drop) + r["ml_part"]) for r in rows], float)
    d = {"auc": roc_auc_score(y, s), "ap": average_precision_score(y, s)}
    for t in (30, 60):
        d[f"tpr_gt{t}"] = float((s[y == 1] > t).mean()); d[f"fpr_gt{t}"] = float((s[y == 0] > t).mean())
    out["variants"][nm] = d
srcs = sorted({k for r in rows for k in r["comp"]})
out["source_rates"] = {k: {"phish": float(np.mean([r["comp"].get(k, 0) > 0 for r in rows if r["y"] == 1])), "ham": float(np.mean([r["comp"].get(k, 0) > 0 for r in rows if r["y"] == 0]))} for k in srcs}
out["with_links"] = {"phish": float(np.mean([r["links"] > 0 for r in rows if r["y"] == 1])), "ham": float(np.mean([r["links"] > 0 for r in rows if r["y"] == 0]))}
json.dump(out, open("results_email.json", "w"), indent=1)
print(json.dumps(out, indent=1)); print("done", round(time.time() - t0), "s")
