#!/usr/bin/env python3
"""Era-matched evaluation of the PhishGuard e-mail branch with CONTEMPORARY legitimate e-mail (reviewer issue 3).

Why: public legitimate e-mail corpora with full headers are old (SpamAssassin, 2002), which confounds header
indicators (SPF/DKIM/DMARC) with era. The only practical source of recent legitimate mail with headers is the
authors' own mailboxes. This script runs entirely on your computer and writes only aggregate numbers
(no subjects, addresses or bodies) to email_local_results.json, which is what goes into the paper.

How to export legitimate e-mails (aim for >= 1,000 messages from 2025-2026, from several people's inboxes,
NOT newsletters only; include personal, institutional, transactional and mailing-list mail):
  * Gmail: open a message > three dots > "Download message" (.eml); or Google Takeout > Mail (.mbox).
  * Outlook: drag messages to a folder on disk (.eml/.msg; save as .eml).
  * Thunderbird: select messages > Save As (.eml), or use the ImportExportTools NG add-on (mbox/eml).
Only include messages you are sure are legitimate. Each author should run the script on their own export;
the aggregate JSON files can then be merged.

Phishing side: Phishing Pot (github.com/rf-peixoto/phishing_pot), restricted to the same years via the Date header.

Usage:
  python email_validation_local.py --ham PATH_TO_EML_OR_MBOX_FOLDER --phish PATH_TO/phishing_pot/email --years 2025 2026
"""
import argparse, glob, json, mailbox, os, re
from email.utils import parsedate_to_datetime
import numpy as np
import phishguard as pg
from sklearn.metrics import roc_auc_score, average_precision_score

def load(folder):
    msgs = []
    for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True):
        if f.lower().endswith(".eml"):
            msgs.append(open(f, errors="ignore").read())
        elif f.lower().endswith(".mbox"):
            for m in mailbox.mbox(f):
                msgs.append(m.as_string())
    return msgs

def year(raw):
    m = re.search(r"^Date:\s*(.+)$", raw, re.M)
    try: return parsedate_to_datetime(m.group(1).strip()).year if m else None
    except Exception: return None

def score(raw):
    r = pg.analyze_email(raw, live=False); comp = {}
    for x in r["reasons"]: comp[x["source"]] = comp.get(x["source"], 0) + (x.get("points") or 0)
    ml = r["ml"]["max_link_risk"]; return r["risk_score"], comp, (0.5 * ml if ml >= 40 else 0)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--ham", required=True); a.add_argument("--phish", required=True)
    a.add_argument("--years", nargs="+", type=int, default=[2025, 2026]); a = a.parse_args()
    pg.ensure_models(False)
    ham = [m for m in load(a.ham) if year(m) in a.years]
    ph = [open(f, errors="ignore").read() for f in glob.glob(os.path.join(a.phish, "*.eml"))]; ph = [m for m in ph if year(m) in a.years]
    rows = []
    for lab, msgs in ((1, ph), (0, ham)):
        for m in msgs:
            try: s, comp, mlp = score(m); rows.append((lab, s, comp, mlp))
            except Exception: pass
    y = np.array([r[0] for r in rows]); out = {"years": a.years, "n_phish": int(y.sum()), "n_ham": int((1 - y).sum()), "variants": {}}
    V = {"Full e-mail score": None, "Without SPF/DKIM/DMARC": {"authentication"}, "Content, links and URL model only": {"authentication", "sender", "sender domain"}}
    for nm, drop in V.items():
        s = np.array([r[1] if drop is None else min(100, sum(v for k, v in r[2].items() if k not in drop) + r[3]) for r in rows], float)
        out["variants"][nm] = {"auc": roc_auc_score(y, s), "ap": average_precision_score(y, s),
                               "tpr_gt30": float((s[y == 1] > 30).mean()), "fpr_gt30": float((s[y == 0] > 30).mean()),
                               "tpr_gt60": float((s[y == 1] > 60).mean()), "fpr_gt60": float((s[y == 0] > 60).mean())}
    srcs = sorted({k for r in rows for k in r[2]})
    out["source_rates"] = {k: {"phish": float(np.mean([r[2].get(k, 0) > 0 for r in rows if r[0] == 1])), "ham": float(np.mean([r[2].get(k, 0) > 0 for r in rows if r[0] == 0]))} for k in srcs}
    json.dump(out, open("email_local_results.json", "w"), indent=1); print(json.dumps(out, indent=1))
