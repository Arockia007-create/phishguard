#!/usr/bin/env python3
"""Unit tests for the PhishGuard decision layer: the code, Eq. (3) and Algorithm 2 must agree.
Run:  python test_scoring.py   (no models, no network)"""
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phishguard as pg

n = 0
def check(cond, msg):
    global n
    assert cond, "FAILED: " + msg
    n += 1

# 1. band boundaries (Low 0-30, Medium 31-60, High 61-80, Critical 81-100)
for score, band in [(0, "low"), (30, "low"), (31, "medium"), (60, "medium"), (61, "high"), (80, "high"), (81, "critical"), (100, "critical")]:
    check(pg.level_for(score)[0] == band, f"level_for({score}) == {band}")

# 2. worked examples: (fused p, evidence points, trusted, benign_live) -> (score, kappa, band)
cases = [
    (0.00, [], False, False, 0, 1.0, "low"),
    (0.05, [], False, False, 5, 1.0, "low"),
    (0.30, [], False, False, 30, 1.0, "low"),
    (0.31, [], False, False, 31, 1.0, "medium"),
    (0.20, [28], False, False, 48, 1.0, "medium"),             # close typo + modest model probability
    (0.50, [10, 6], False, False, 66, 1.0, "high"),
    (0.62, [18], False, False, 80, 1.0, "high"),
    (0.63, [18], False, False, 81, 1.0, "critical"),
    (0.90, [28, 25], False, False, 100, 1.0, "critical"),      # 90 + min(55, 53) = 143 -> clipped to 100
    (1.00, [30, 30], False, False, 100, 1.0, "critical"),      # evidence capped at 55; clipped
    (0.92, [], True, False, 32, 0.35, "medium"),                # well-known domain, no evidence: discounted
    (0.22, [10], True, False, 11, 0.35, "low"),
    (0.90, [30], True, False, 100, 1.0, "critical"),            # well-known but 30 points of evidence: NOT discounted
    (0.20, [25], True, False, 45, 1.0, "medium"),               # override threshold is inclusive at 25
    (0.20, [24], True, False, 15, 0.35, "low"),                 # just below the threshold: discounted
    (0.80, [], False, True, 44, 0.55, "medium"),                # live-verified benign evidence
    (0.20, [], False, True, 11, 0.55, "low"),
    (0.20, [], True, True, 7, 0.35, "low"),                     # trusted wins over benign (no double discount)
]
for p, pts, tr, bn, exp_score, exp_k, exp_band in cases:
    s, k = pg.combine_score(p, pts, tr, bn)
    check(s == exp_score, f"score p={p} pts={pts} trusted={tr} benign={bn}: got {s}, expected {exp_score}")
    check(k == exp_k, f"kappa p={p} pts={pts}: got {k}, expected {exp_k}")
    check(pg.level_for(s)[0] == exp_band, f"band p={p} pts={pts}: got {pg.level_for(s)[0]}, expected {exp_band}")

# 3. the function equals Eq. (3) written out literally, is always in [0,100], and is monotone in p and in the points
def eq3(p, pts, kappa):
    return int(round(max(0.0, min(100.0, kappa * (100 * p + min(55, sum(pts)))))))
rng = random.Random(1)
for _ in range(2000):
    p = rng.random(); pts = [rng.choice([3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 25, 28, 30]) for _ in range(rng.randint(0, 6))]
    tr, bn = rng.random() < 0.3, rng.random() < 0.3
    s, k = pg.combine_score(p, pts, tr, bn)
    check(s == eq3(p, pts, k), "code equals Eq. (3)")
    check(0 <= s <= 100, "score within 0..100")
    s2, _ = pg.combine_score(min(1.0, p + 0.1), pts, tr, bn)
    check(s2 >= s, "monotone in p")
    s3, _ = pg.combine_score(p, pts + [5], tr, bn)
    check(s3 >= s or (tr and sum(pts) < pg.TRUST_OVERRIDE_POINTS <= sum(pts) + 5), "monotone in evidence, except at the trust-override threshold")
print(f"all {n} checks passed")
