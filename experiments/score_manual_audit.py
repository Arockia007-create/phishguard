#!/usr/bin/env python3
"""Scores the filled manual-audit sheets in results/manual_audit/ (error rates with 95% Wilson intervals)."""
import csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from rev_common import wilson
D = Path(__file__).resolve().parents[1] / "results" / "manual_audit"
for fn, col, bad in (("phishing_database_200.csv", "label_phishing (yes/no/unsure)", "no"), ("fz_benign_200.csv", "label_legitimate (yes/no/unsure)", "no"),
                     ("brand_flags_openphish_200.csv", "impersonates_named_brand (yes/no/unsure)", "no")):
    rows = list(csv.DictReader(open(D / fn))); lab = [r[col].strip().lower() for r in rows if r[col].strip()]
    dec = [l for l in lab if l in ("yes", "no")]; k = sum(l == bad for l in dec); n = len(dec)
    if n:
        lo, hi = wilson(k, n); u = len(lab) - n; lo2, hi2 = wilson(k + u, len(lab))
        print(f"{fn}: {len(lab)} labelled, {u} unsure; '{bad}' = {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]; "
              f"counting unsure as '{bad}': {k + u}/{len(lab)} = {(k + u) / len(lab):.3f} [{lo2:.3f}, {hi2:.3f}]")
    else: print(f"{fn}: not labelled yet")
