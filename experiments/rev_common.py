"""Shared helpers for the major-revision experiments (rev_*.py).
External data directory EXT (default /tmp/ds) must contain the files listed in the README; Phishing.Database and the
OpenDNS list are read from phishguard_data/cache (pinned versions, see Table 4 of the manuscript)."""
import csv, gzip, json, math, os, random, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import phishguard as pg                                     # noqa: E402

pg.synth_legit_domain = lambda rng: "google.com"           # no synthetic legitimate domains (as in the manuscript)
pg.TRANCO_URL = "http://127.0.0.1:9/unreachable"           # Tranco was unreachable in the original study as well
_orig_download = pg.download
def _cached(url, dest, max_age_days=7, timeout=60):        # always use the pinned files in the cache
    dest = Path(dest)
    if dest.exists():
        return dest
    raise RuntimeError("offline")
pg.download = _cached

from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

EXT = os.environ.get("EXT", "/tmp/ds")
SEEDS = list(range(42, 52))
N = 10000
H = pg.FEATURES


def with_scheme(u):
    u = u.strip()
    return u if re.match(r"^https?://", u, re.I) else "http://" + u


def load_external():
    S = {}
    S["pdd_legit"] = [with_scheme(u) for u in json.load(open(f"{EXT}/pdd/input/data_legitimate_36400.json"))]
    S["pdd_phish"] = [with_scheme(u) for u in json.load(open(f"{EXT}/pdd/input/data_phishing_37175.json"))]
    S["fz_good"] = [with_scheme(r[0]) for r in csv.reader(open(f"{EXT}/Using-machine-learning-to-detect-malicious-URLs/data/data.csv", errors="ignore")) if len(r) == 2 and r[1] == "good"]
    S["fz_bad"] = [with_scheme(r[0]) for r in csv.reader(open(f"{EXT}/Using-machine-learning-to-detect-malicious-URLs/data/data.csv", errors="ignore")) if len(r) == 2 and r[1] == "bad"]
    S["op_feed"] = [l.strip() for l in open(f"{EXT}/openphish/feed.txt", errors="ignore") if l.strip().lower().startswith(("http://", "https://"))]
    S["op_hist"] = json.load(open(f"{EXT}/openphish_first_seen.json"))   # url -> first day seen in the public feed
    pop, tail = [], []
    for r in csv.reader(gzip.open(f"{EXT}/crux.csv.gz", "rt")):
        if r[0] == "origin":
            continue
        rk = int(r[1])
        if rk <= 10000: pop.append(r[0])
        elif rk >= 500000: tail.append(r[0])
    S["crux_pop"], S["crux_tail"] = pop, tail
    return S


def pdb_lines():
    return [l for l in pg._read_lines(pg.CACHE / "phishing-links-ACTIVE.txt") if l.lower().startswith(("http://", "https://")) and len(l) <= 2000]


FEAT_CACHE = {}
def parse_one(u):
    if u in FEAT_CACHE:
        return FEAT_CACHE[u]
    try:
        p = pg.parse_url(u); t = pg.typo_analysis(p); f = pg.url_features(p, t)
        item = (u, p["registered"], np.array(pg.feature_vector(f), dtype=np.float32), p, t, f)
    except Exception:
        item = None
    FEAT_CACHE[u] = item
    return item


def parse_all(urls):
    return [x for x in (parse_one(u) for u in urls) if x is not None]


def capped(urls, rng, n, cap=12, exclude=frozenset()):
    urls = list(dict.fromkeys(urls)); rng.shuffle(urls); cnt = {}; out = []
    for u in urls:
        it = parse_one(u)
        if it is None or it[1] in exclude or cnt.get(it[1], 0) >= cap:
            continue
        cnt[it[1]] = cnt.get(it[1], 0) + 1; out.append(it)
        if len(out) >= n:
            break
    return out


def t1_items(seed):
    df = pg.build_dataset(per_class=N, seed=seed)
    out = []
    for u, y in zip(df.url.tolist(), df.label.values):
        it = parse_one(u)
        if it is not None:
            out.append((it, int(y)))
    return out


def gsplit(groups, y, seed):
    idx = np.arange(len(y))
    tr, te = next(GroupShuffleSplit(1, test_size=0.20, random_state=seed).split(idx, y, groups))
    t2, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(tr, y[tr], groups[tr]))
    return tr[t2], tr[va], te


def new_cat(s, it=700):
    return CatBoostClassifier(iterations=it, depth=6, learning_rate=0.08, random_seed=s, verbose=0, thread_count=2, early_stopping_rounds=60)


def new_xgb(s, n=700, early=True):
    kw = dict(early_stopping_rounds=60) if early else {}
    return XGBClassifier(n_estimators=n, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                         eval_metric="logloss", n_jobs=2, random_state=s, **kw)


def fit_pair(Xtr, ytr, Xva, yva, seed):
    cat = new_cat(seed).fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
    xg = new_xgb(seed); xg.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return cat, xg


def ece(y, p):
    b = np.linspace(0, 1, 11); e = 0.0
    for lo, hi in zip(b[:-1], b[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), f1=float(f1_score(y, pred, zero_division=0)),
                auc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else None, ap=float(average_precision_score(y, p)) if len(set(y)) > 1 else None,
                fpr=float(fp / max(fp + tn, 1)), brier=float(brier_score_loss(y, p)), ece=ece(y, p))


def thr_at_fpr(y, p, a):
    fpr, tpr, th = roc_curve(y, p); ok = np.where(fpr <= a)[0]
    return float(th[ok[-1]])


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def corrected_t(d, ratio):
    """Nadeau-Bengio corrected resampled t-test; returns (t, two-sided p)."""
    from scipy import stats
    d = np.asarray(d, float); J = len(d); v = d.var(ddof=1)
    if v == 0:
        return 0.0, 1.0
    t = d.mean() / math.sqrt((1 / J + ratio) * v)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def save(obj, path):
    json.dump(obj, open(path, "w"), indent=1, default=float)


def load(path, default):
    return json.load(open(path)) if os.path.exists(path) else default
