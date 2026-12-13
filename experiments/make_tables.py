#!/usr/bin/env python3
"""Writes the LaTeX tables of the revised manuscript and numbers.json (every number quoted in the text) from results/*.json.
Usage: python make_tables.py OUTDIR"""
import csv, gzip, json, math, random, sys
from pathlib import Path
import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
J = lambda f: json.load(open(RES / f))
A, B, P, X2, X, SH, X3 = J("rev_A.json"), J("rev_B.json"), J("results.json"), J("results_extra2.json"), J("results_extra.json"), J("results_shift.json"), J("results_extra3.json")
D = J("rev_D.json") if (RES / "rev_D.json").exists() else {}
C = J("rev_C.json") if (RES / "rev_C.json").exists() else {}
SEEDS = [str(s) for s in range(42, 52)]
NUM = {}

def ms(v, d=3): v = np.asarray(v, float); return f"{v.mean():.{d}f}\\,$\\pm$\\,{v.std(ddof=1):.{d}f}"
def pct(x, d=1): return f"{100 * x:.{d}f}\\%"
def wil(k, n, z=1.959963984540054):
    ph = k / n; dd = 1 + z * z / n; c = (ph + z * z / (2 * n)) / dd; h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / dd
    return c - h, c + h
def ctest(d, ratio):
    d = np.asarray(d, float); J_ = len(d); v = d.var(ddof=1)
    if v == 0: return 1.0
    t = d.mean() / math.sqrt((1 / J_ + ratio) * v); return float(2 * stats.t.sf(abs(t), J_ - 1))
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = [0.0] * m; run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj
def fp(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def w(name, s): (OUT / name).write_text(s)
ratio = P["runs"]["42"]["n_test"] / P["runs"]["42"]["n_train"]
seedsA = [s for s in SEEDS if s in A["runs"]]

# ============ learners (Table main) ============
def per_seed(model, metric):
    out = []
    for s in SEEDS:
        if model == "Character CNN": out.append(X2["cnn"][s][{"roc_auc": "auc"}.get(metric, metric)])
        elif model == "Character transformer": out.append(A["runs"][s]["transformer"][{"roc_auc": "auc"}.get(metric, metric)])
        else: out.append(P["runs"][s]["models"][model][metric])
    return np.array(out)
MODELS = [("CatBoost (deployed)", "CatBoost"), ("XGBoost", "XGBoost"), ("Soft vote (CatBoost + XGBoost)", "CatBoost + XGBoost (soft vote)"),
          ("LightGBM", "LightGBM"), ("Random Forest", "Random Forest"), ("Logistic regression", "Logistic Regression"),
          ("Char $n$-gram TF-IDF + LR", "Char n-gram TF-IDF + LR"), ("Character CNN", "Character CNN"), ("Character transformer", "Character transformer")]
have_tf = all("transformer" in A["runs"].get(s, {}) for s in SEEDS)
rows, ps, deltas = [], [], {}
ref = per_seed("CatBoost", "f1"); refauc = per_seed("CatBoost", "roc_auc")
for lab, key in MODELS[1:]:
    if key == "Character transformer" and not have_tf: continue
    d = ref - per_seed(key, "f1"); deltas[lab] = d; ps.append(ctest(d, ratio))
adj = dict(zip(deltas, holm(ps)))
cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "fpr"]
means = {lab: {c: per_seed(key, c).mean() for c in cols} for lab, key in MODELS if key != "Character transformer" or have_tf}
best = {c: (min if c == "fpr" else max)(means, key=lambda l: means[l][c]) for c in cols}
for lab, key in MODELS:
    if key == "Character transformer" and not have_tf: continue
    cells = []
    for c in cols:
        t = ms(per_seed(key, c)); cells.append(f"\\textbf{{{t}}}" if best[c] == lab else t)
    dl = "--" if lab.startswith("CatBoost") else f"{deltas[lab].mean():+.3f}"; pp = "--" if lab.startswith("CatBoost") else fp(adj[lab])
    rows.append(f"{lab} & " + " & ".join(cells) + f" & {dl} & {pp}\\\\")
w("v6_main.tex", "\\begin{tabular}{@{}lcccccccc@{}}\\toprule\nModel & Accuracy & Precision & Recall & F1 & ROC-AUC & FPR & $\\Delta$F1 & $p$ (Holm)\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
NUM.update(f1_cat=f"{ref.mean():.3f}", auc_cat=f"{refauc.mean():.3f}", f1_vote=f"{per_seed('CatBoost + XGBoost (soft vote)', 'f1').mean():.3f}",
           auc_vote=f"{per_seed('CatBoost + XGBoost (soft vote)', 'roc_auc').mean():.3f}", fpr_cat=f"{per_seed('CatBoost', 'fpr').mean():.3f}",
           dF1_vote=f"{-deltas['Soft vote (CatBoost + XGBoost)'].mean():+.3f}", p_vote=fp(adj['Soft vote (CatBoost + XGBoost)']),
           f1_cnn=f"{per_seed('Character CNN', 'f1').mean():.3f}", auc_cnn=f"{per_seed('Character CNN', 'roc_auc').mean():.3f}",
           p_lr=fp(adj["Logistic regression"]), p_rf=fp(adj["Random Forest"]), p_lgbm=fp(adj["LightGBM"]), p_ngram=fp(adj["Char $n$-gram TF-IDF + LR"]),
           p_cnn=fp(adj["Character CNN"]), auc_t1=f"{refauc.mean():.3f}")
NUM["holm_n"] = str(len(ps))
if have_tf:
    NUM.update(f1_tf=f"{per_seed('Character transformer', 'f1').mean():.3f}", auc_tf=f"{per_seed('Character transformer', 'roc_auc').mean():.3f}", p_tf=fp(adj["Character transformer"]),
               tf_ext_auc=f"{np.mean([A['runs'][s]['transformer_external_auc'] for s in SEEDS]):.3f}")
NUM["cat_ext_auc"] = f"{np.mean([A['runs'][s]['catboost_external_auc'] for s in seedsA]):.3f}"
NUM["vote_ext_auc"] = f"{np.mean([A['runs'][s]['soft_vote_external_auc'] for s in seedsA]):.3f}"
brier_c = per_seed("CatBoost", "brier"); brier_v = per_seed("CatBoost + XGBoost (soft vote)", "brier")
NUM.update(brier_cat=f"{brier_c.mean():.3f}", brier_vote=f"{brier_v.mean():.3f}", ece_cat=f"{per_seed('CatBoost', 'ece').mean():.3f}", ece_vote=f"{per_seed('CatBoost + XGBoost (soft vote)', 'ece').mean():.3f}",
           best_iter_cat=str(A["runs"]["42"]["best_iter"]["CatBoost"]), best_iter_xgb=str(A["runs"]["42"]["best_iter"]["XGBoost"]))

# ============ operating points of the deployed CatBoost (from raw predictions) ============
if (RES / "predictions" / "T1_seed42.csv.gz").exists():
    from sklearn.metrics import roc_curve, average_precision_score
    op = {a: [] for a in (0.01, 0.05, 0.10)}; aps = []
    for s in SEEDS:
        rows_ = list(csv.DictReader(gzip.open(RES / "predictions" / f"T1_seed{s}.csv.gz", "rt")))
        va = [(int(r["label"]), float(r["p_catboost"])) for r in rows_ if r["split"] == "validation"]
        te = [(int(r["label"]), float(r["p_catboost"])) for r in rows_ if r["split"] == "test"]
        yv, pv = np.array([a for a, b in va]), np.array([b for a, b in va]); yt, pt = np.array([a for a, b in te]), np.array([b for a, b in te])
        aps.append(average_precision_score(yt, pt))
        fpr_t, tpr_t, _ = roc_curve(yt, pt)
        for a in op:
            fv, tv, th = roc_curve(yv, pv); t = th[np.where(fv <= a)[0][-1]]
            pr = pt >= t; tp = (pr & (yt == 1)).sum(); fpn = (pr & (yt == 0)).sum()
            op[a].append((tpr_t[fpr_t <= a].max(), fpn / (yt == 0).sum(), tp / (yt == 1).sum(), tp / max(tp + fpn, 1)))
    rws = []
    for a, v in op.items():
        v = np.array(v); rws.append(f"{int(a * 100)}\\% & {ms(v[:, 0])} & {ms(v[:, 1])} & {ms(v[:, 2])} & {ms(v[:, 3])}\\\\")
    w("v6_operating.tex", "\\begin{tabular}{@{}lcccc@{}}\\toprule\nTarget FPR & Max.\\ TPR (test) & Test FPR & Test TPR & Precision\\\\\\midrule\n" + "\n".join(rws) + "\n\\bottomrule\n\\end{tabular}")
    v1 = np.array(op[0.01]); tpr1, fpr1 = v1[:, 2].mean(), v1[:, 1].mean(); prec01 = tpr1 * 0.01 / (tpr1 * 0.01 + fpr1 * 0.99)
    NUM.update(op1_tpr=f"{tpr1:.3f}", op1_fpr=pct(fpr1), op1_prec=f"{v1[:, 3].mean():.3f}", op1_prec_prev=f"{prec01:.2f}", ap_cat=f"{np.mean(aps):.3f}")

# ============ shortcut (+ natural test) ============
sc = X2["shortcut"]; rs = []
def srow(lab, vals): return f"{lab} & " + " & ".join(ms([v[c] for v in vals]) for c in ("accuracy", "precision", "recall", "f1", "fpr")) + "\\\\"
for tr_, trl in (("naive", "Naive"), ("neutral", "Path-neutral")):
    for te_, tel in (("on_naive", "Naive"), ("on_neutral", "Path-neutral")):
        rs.append(srow(f"{trl} & {tel}", [sc[s][tr_][te_] for s in SEEDS]))
rs.append("\\midrule")
for tname, tl in (("Sahingoz legitimate", "Natural (Sahingoz legit.)"), ("Malicious-URL corpus legitimate", "Natural (FZ-benign)")):
    for mk, ml in (("naive", "Naive"), ("path-neutral", "Path-neutral")):
        vals = [B["runs"][f"T1_{s}"]["natural_shortcut"][tname][mk] for s in SEEDS if f"T1_{s}" in B["runs"]]
        rs.append(srow(f"{ml} & {tl}", vals))
w("v6_shortcut.tex", "\\begin{tabular}{@{}llccccc@{}}\\toprule\nTrained on & Tested on & Acc. & Prec. & Recall & F1 & FPR\\\\\\midrule\n" + "\n".join(rs) + "\n\\bottomrule\n\\end{tabular}")
seedsB = [s for s in SEEDS if f"T1_{s}" in B["runs"]]
nat = lambda t, m, c: np.mean([B["runs"][f"T1_{s}"]["natural_shortcut"][t][m][c] for s in seedsB])
NUM.update(sc_naive_acc=pct(np.mean([sc[s]["naive"]["on_naive"]["accuracy"] for s in SEEDS])), sc_naive_on_neutral=pct(np.mean([sc[s]["naive"]["on_neutral"]["accuracy"] for s in SEEDS])),
           sc_naive_fpr_neutral=pct(np.mean([sc[s]["naive"]["on_neutral"]["fpr"] for s in SEEDS])), sc_neutral_on_naive=pct(np.mean([sc[s]["neutral"]["on_naive"]["accuracy"] for s in SEEDS])),
           sc_neutral_on_neutral=pct(np.mean([sc[s]["neutral"]["on_neutral"]["accuracy"] for s in SEEDS])),
           nat_naive_fpr=pct(min(nat("Sahingoz legitimate", "naive", "fpr"), nat("Malicious-URL corpus legitimate", "naive", "fpr"))),
           nat_naive_acc_s=pct(nat("Sahingoz legitimate", "naive", "accuracy")), nat_neutral_acc_s=pct(nat("Sahingoz legitimate", "path-neutral", "accuracy")),
           nat_naive_acc_f=pct(nat("Malicious-URL corpus legitimate", "naive", "accuracy")), nat_neutral_acc_f=pct(nat("Malicious-URL corpus legitimate", "path-neutral", "accuracy")),
           nat_neutral_fpr_s=pct(nat("Sahingoz legitimate", "path-neutral", "fpr")), nat_neutral_fpr_f=pct(nat("Malicious-URL corpus legitimate", "path-neutral", "fpr")),
           nat_n=f"{int(np.mean([B['runs'][f'T1_{s}']['natural_shortcut']['Sahingoz legitimate']['n'] for s in seedsB])):,}")

# ============ cross-source with Wilson intervals ============
SETS = [("OpenPhish feed 30 Nov. 2026", "OpenPhish snapshot, 30 Nov.\\ 2026 (TPR)"), ("OpenPhish Nov. 2026 (enlarged)", "OpenPhish, first seen Nov.\\ 2026 (TPR)"),
        ("Sahingoz phishing", "Sahingoz et al.\\ phishing (TPR)"), ("Sahingoz legitimate", "Sahingoz et al.\\ legitimate, real paths (FPR)"),
        ("Malicious-URL corpus legitimate", "FZ-benign, real paths (FPR)"), ("CrUX popular", "CrUX popular origins (FPR)"), ("CrUX long tail", "CrUX long-tail origins (FPR)")]
def pooled(cfg, nm):
    ks = [B["runs"][f"{cfg}_{s}"]["external"][nm]["k"] for s in SEEDS if f"{cfg}_{s}" in B["runs"]]; ns = [B["runs"][f"{cfg}_{s}"]["external"][nm]["n"] for s in SEEDS if f"{cfg}_{s}" in B["runs"]]
    return sum(ks), sum(ns), np.mean(ns), np.array(ks) / np.array(ns)
rws = []
for nm, lab in SETS:
    cells = []
    for cfg in ("T1", "T2", "T3"):
        k, n, nps, r = pooled(cfg, nm); lo, hi = wil(r.mean() * nps, nps); cells.append(f"{r.mean():.3f} [{lo:.3f}, {hi:.3f}]")
    rws.append(f"{lab} & {int(round(pooled('T1', nm)[2])):,} & " + " & ".join(cells) + "\\\\")
    if nm == "Sahingoz phishing": rws.append("\\midrule")
indist = [f"{np.mean([B['runs'][f'{c}_{s}']['in_dist']['auc'] for s in SEEDS if f'{c}_{s}' in B['runs']]):.3f}" for c in ("T1", "T2", "T3")]
rws.append("\\midrule\nIn-distribution ROC-AUC (own test split) & -- & " + " & ".join(indist) + "\\\\")
w("v6_cross.tex", "\\begin{tabular}{@{}lcccc@{}}\\toprule\nExternal test set & $n$/seed & T1: path-neutral & T2: + real-path legit. & T3: real vs.\\ real\\\\\\midrule\n" + "\n".join(rws) + "\n\\bottomrule\n\\end{tabular}")
for cfg in ("T1", "T2", "T3"):
    for nm, key in (("OpenPhish feed 30 Nov. 2026", "opsnap"), ("OpenPhish Nov. 2026 (enlarged)", "opnov"), ("Sahingoz phishing", "pddph"), ("Sahingoz legitimate", "pddlg"),
                    ("Malicious-URL corpus legitimate", "fz"), ("CrUX popular", "cruxpop"), ("CrUX long tail", "cruxtail")):
        k, n, nps, r = pooled(cfg, nm); lo, hi = wil(r.mean() * nps, nps)
        NUM[f"{cfg}_{key}"] = pct(r.mean()); NUM[f"{cfg}_{key}_ci"] = f"{100 * lo:.1f}--{100 * hi:.1f}\\%"; NUM[f"{cfg}_{key}_n"] = f"{int(round(nps)):,}"
        NUM[f"{cfg}_{key}_sd"] = f"{100 * r.std(ddof=1):.1f}"
NUM.update(auc_T3=indist[2], auc_T2=indist[1])

# ============ time ============
months = sorted(B["runs"]["T1_42"]["monthly"])
def mon(cfg):
    return np.array([[B["runs"][f"{cfg}_{s}"]["monthly"][m]["k"] / B["runs"][f"{cfg}_{s}"]["monthly"][m]["n"] for m in months] for s in seedsB])
M1 = mon("T1").mean(0); pre = [i for i, m in enumerate(months) if m <= "2025-12"]; post = [i for i, m in enumerate(months) if m >= "2026-01"]
NUM.update(time_t1_min=pct(M1.min()), time_t1_max=pct(M1.max()), time_pre=pct(M1[pre].mean()), time_post=pct(M1[post].mean()), n_months=str(len(months)))
slope = np.polyfit(np.arange(len(post)), M1[post], 1)[0]; NUM["time_slope"] = f"{100 * slope:+.2f}"
M3 = mon("T3").mean(0); NUM.update(time_t3_min=pct(M3.min()), time_t3_max=pct(M3.max()))
ch = [B["runs"][f"T1_{s}"]["chronological"] for s in seedsB]; qs = sorted(ch[0]["by_quarter"])
crow = []
for q in qs:
    a = np.array([c["by_quarter"][q]["tpr_chronological"] for c in ch]); b = np.array([c["by_quarter"][q]["tpr_time_mixed"] for c in ch])
    crow.append(f"{q.replace('-', ' ')} & {ms(a)} & {ms(b)} & {ms(a - b)}\\\\")
fa = np.array([c["legit_test_fpr"] for c in ch]); fb = np.array([c["random_legit_test_fpr"] for c in ch])
crow.append(f"\\midrule\nFPR, T1 legitimate test & {ms(fa)} & {ms(fb)} & {ms(fa - fb)}\\\\")
w("v6_chrono.tex", "\\begin{tabular}{@{}lccc@{}}\\toprule\nTest quarter (TPR) & Chronological & Time-mixed & Difference\\\\\\midrule\n" + "\n".join(crow) + "\n\\bottomrule\n\\end{tabular}")
diffs = np.array([[c["by_quarter"][q]["tpr_chronological"] - c["by_quarter"][q]["tpr_time_mixed"] for q in qs] for c in ch])
NUM.update(chrono_lo=f"{abs(diffs.mean(0)).min() * 100:.1f}", chrono_hi=f"{abs(diffs.mean(0)).max() * 100:.1f}", chrono_all_lower=str(bool((diffs.mean(0) < 0).all())))
NUM.update(chrono_diff_min=f"{100 * diffs.mean(0).min():.1f}", chrono_diff_max=f"{100 * diffs.mean(0).max():.1f}", chrono_first=pct(np.mean([c['by_quarter'][qs[0]]['tpr_chronological'] for c in ch])),
           chrono_last=pct(np.mean([c['by_quarter'][qs[-1]]['tpr_chronological'] for c in ch])), chrono_ntrain=f"{int(np.mean([c['n_train_phish'] for c in ch])):,}")
NUM["n_op_hist"] = f"{len(json.load(open('/tmp/ds/openphish_first_seen.json'))):,}"

# ============ form-matched protocol ============
mt = [B["runs"][f"T1_{s}"]["matched"] for s in seedsB]
NUM.update(auc_matched=f"{np.mean([m['in_dist']['auc'] for m in mt]):.3f}", f1_matched=f"{np.mean([m['in_dist']['f1'] for m in mt]):.3f}", n_matched=f"{int(np.mean([m['n'] for m in mt])):,}",
           matched_rec=f"{np.mean([m['recall_unedited'] for m in mt]):.3f}", matched_rec_www=f"{np.mean([m['recall_www'] for m in mt]):.3f}",
           matched_len=f"{np.mean([m['mean_len'][0] for m in mt]):.1f} versus {np.mean([m['mean_len'][1] for m in mt]):.1f}",
           matched_hostlen=f"{np.mean([m['mean_host_len'][0] for m in mt]):.1f} versus {np.mean([m['mean_host_len'][1] for m in mt]):.1f}")
mrow = []
for nm, lab in (("OpenPhish Nov. 2026 (enlarged)", "OpenPhish, Nov.\\ 2026 (TPR)"), ("Sahingoz phishing", "Sahingoz et al.\\ phishing (TPR)"), ("Sahingoz legitimate", "Sahingoz et al.\\ legitimate (FPR)"),
                ("Malicious-URL corpus legitimate", "FZ-benign (FPR)"), ("CrUX popular", "CrUX popular (FPR)"), ("CrUX long tail", "CrUX long tail (FPR)")):
    a = np.array([m["external"][nm]["k"] / m["external"][nm]["n"] for m in mt]); b = pooled("T1", nm)[3][:len(a)]
    mrow.append(f"{lab} & {ms(b)} & {ms(a)}\\\\")
    NUM["matched_" + nm.split()[0].lower()[:4] + ("_" + nm.split()[1][:3].lower() if len(nm.split()) > 1 else "")] = pct(a.mean())
t1a = np.array([B["runs"][f"T1_{s}"]["in_dist"]["auc"] for s in seedsB]); t1f = np.array([B["runs"][f"T1_{s}"]["in_dist"]["f1"] for s in seedsB])
NUM["auc_t1v"] = f"{t1a.mean():.3f}"
mrow = [f"In-distribution F1 & {ms(t1f)} & {ms([m['in_dist']['f1'] for m in mt])}\\\\", f"In-distribution ROC-AUC & {ms(t1a)} & {ms([m['in_dist']['auc'] for m in mt])}\\\\",
        f"Recall after adding ``www.'' & -- & {ms([m['recall_www'] for m in mt])}\\\\", "\\midrule"] + mrow
w("v6_matched.tex", "\\begin{tabular}{@{}lcc@{}}\\toprule\nMeasure & T1 (path-neutral) & Form-matched\\\\\\midrule\n" + "\n".join(mrow) + "\n\\bottomrule\n\\end{tabular}")

# ============ trusted-domain discount ============
tc = [B["runs"][f"T1_{s}"]["trusted_compromised"] for s in seedsB]
NUM.update(tc_n=f"{int(np.mean([t['n'] for t in tc])):,}", tc_dom=f"{int(np.mean([t['n_domains'] for t in tc]))}", tc_p=pct(np.mean([t['p>=0.5'] for t in tc])),
           tc_with60=pct(np.mean([t['with_discount']['R>60'] for t in tc])), tc_without60=pct(np.mean([t['without_discount']['R>60'] for t in tc])),
           tc_with30=pct(np.mean([t['with_discount']['R>30'] for t in tc])), tc_override=pct(np.mean([t['override_share'] for t in tc])))

# ============ LOGO ablation + lists (CatBoost) ============
rws = []; base_f = np.array([A["runs"][s]["base"]["CatBoost"]["f1"] for s in seedsA]); base_a = np.array([A["runs"][s]["base"]["CatBoost"]["auc"] for s in seedsA])
rws.append(f"All 43 features & {ms(base_f)} & {ms(base_a)} & -- & --\\\\\\midrule")
groups = list(A["runs"]["42"]["logo"]); pl = []
for g in groups:
    a = np.array([A["runs"][s]["logo"][g]["CatBoost"]["auc"] for s in seedsA]); pl.append(ctest(base_a - a, ratio))
pla = holm(pl); NUM["logo"] = {}
for g, pp in zip(groups, pla):
    f = np.array([A["runs"][s]["logo"][g]["CatBoost"]["f1"] for s in seedsA]); a = np.array([A["runs"][s]["logo"][g]["CatBoost"]["auc"] for s in seedsA])
    rws.append(f"-- {g} & {ms(f)} & {ms(a)} & {(a - base_a).mean():+.3f} & {fp(pp)}\\\\"); NUM[f"logo_{g.split()[0].lower()}"] = f"{(a - base_a).mean():+.3f}"; NUM[f"logo_{g.split()[0].lower()}_p"] = fp(pp)
rws.append("\\midrule")
for key, lab in (("lists_removed", "-- all list-based features"), ("lists_derived", "Lists derived from independent data")):
    f = np.array([A["runs"][s][key]["f1"] for s in seedsA]); a = np.array([A["runs"][s][key]["auc"] for s in seedsA])
    vb = np.array([A["runs"][s]["base"]["Soft vote"]["auc"] for s in seedsA]); p_ = ctest(vb - a, ratio)
    rws.append(f"{lab}$^{{*}}$ & {ms(f)} & {ms(a)} & {(a - vb).mean():+.3f} & {fp(p_)}\\\\"); NUM[key] = f"{(a - vb).mean():+.3f}"; NUM[key + "_p"] = fp(p_); NUM[key + "_auc"] = f"{a.mean():.3f}"
w("v6_logo.tex", "\\begin{tabular}{@{}lcccc@{}}\\toprule\nFeature set & F1 & ROC-AUC & $\\Delta$AUC & $p$ (Holm)\\\\\\midrule\n" + "\n".join(rws) + "\n\\bottomrule\n\\end{tabular}")
ab = [A["runs"][s]["abused_share"] for s in seedsA]
NUM.update(abused_legit_test=pct(np.mean([a["legit_test"] for a in ab]), 2), abused_phish_test=pct(np.mean([a["phish_test"] for a in ab])),
           abused_legit_n=f"{np.mean([a['legit_test_n'] for a in ab]):.1f}", dl_tld_overlap=str(A["derived_lists"]["overlap_tlds"]),
           dl_plat_overlap=str(A["derived_lists"]["overlap_platforms"]), dl_kw_overlap=str(A["derived_lists"]["overlap_keywords"]))

# ============ rule layer: per item and sensitivity (in-distribution and pooled external) ============
ev = lambda s, e: A["runs"][s]["evidence"][e]
def evm(e, k, m): return np.mean([ev(s, e)[k][m] for s in seedsA])
rws = []
order = [("model only", "Model only ($100p$)"), ("full", "Decision equation (\\ref{eq:risk})"), ("drop brand_in_path", "-- brand in path"), ("drop brand_in_label", "-- brand inside domain"),
         ("drop homoglyph", "-- look-alike characters"), ("drop close_typo", "-- close typo"), ("drop brand_in_sub", "-- brand in subdomain"), ("drop hosting", "-- hosting platform"),
         ("drop shortener", "-- shortener"), ("drop trusted discount", "-- trusted-domain discount"), ("weights x0.5", "All weights $\\times0.5$"), ("weights x2.0", "All weights $\\times2$"),
         ("cap 35", "Cap 35"), ("cap 1000", "No cap"), ("kappa_T 0.2", "$\\kappa_T=0.2$"), ("kappa_T 0.75", "$\\kappa_T=0.75$")]
for k, lab in order:
    rws.append(f"{lab} & {evm('in-distribution', k, 'auc'):.3f} & {evm('pooled external', k, 'auc'):.3f} & {evm('pooled external', k, 'tpr_hi'):.3f} & {evm('pooled external', k, 'fpr_hi'):.3f}\\\\")
    if k == "full" or k == "drop trusted discount": rws.append("\\midrule")
w("v6_rules.tex", "\\begin{tabular}{@{}lcccc@{}}\\toprule\n & In-dist. & \\multicolumn{3}{c}{Pooled external}\\\\\\cmidrule(l){3-5}\nVariant & AUC & AUC & TPR$_{R>60}$ & FPR$_{R>60}$\\\\\\midrule\n" + "\n".join(rws) + "\n\\bottomrule\n\\end{tabular}")
fires = {k: (np.mean([ev(s, 'in-distribution')['fires'][k][0] for s in seedsA]), np.mean([ev(s, 'in-distribution')['fires'][k][1] for s in seedsA])) for k in ev("42", "in-distribution")["fires"]}
anyfire_ph = None
NUM.update(rule_auc_model=f"{evm('in-distribution', 'model only', 'auc'):.3f}", rule_auc_eq=f"{evm('in-distribution', 'full', 'auc'):.3f}",
           rule_ext_model=f"{evm('pooled external', 'model only', 'auc'):.3f}", rule_ext_eq=f"{evm('pooled external', 'full', 'auc'):.3f}",
           rule_ext_path=f"{evm('pooled external', 'drop brand_in_path', 'auc'):.3f}", rule_ext_x2=f"{evm('pooled external', 'weights x2.0', 'auc'):.3f}",
           rule_ext_x05=f"{evm('pooled external', 'weights x0.5', 'auc'):.3f}", rule_in_x2=f"{evm('in-distribution', 'weights x2.0', 'auc'):.3f}",
           trusted_share_legit_test=pct(np.mean([ev(s, 'in-distribution')['trusted_share'][1] for s in seedsA])),
           fires_path_ph=pct(fires["brand_in_path"][0]), fires_path_lg=pct(fires["brand_in_path"][1]))

# ============ fusion (cross-fitted) ============
fz = lambda s, e, k, m: A["runs"][s]["fusion"][e][k][m]
rws = []
for k, lab in (("Model only (CatBoost)", "Model only (CatBoost $p$)"), ("Model only", "Model only (soft vote $\\bar p$)"), ("Decision equation", "Decision equation (\\ref{eq:risk})"), ("Isotonic (cross-fitted)", "Isotonic, cross-fitted"),
               ("Learned fusion (cross-fitted)", "Learned fusion (\\ref{eq:fusion}), cross-fitted"), ("Isotonic (early-stopping split)", "Isotonic, early-stopping split"),
               ("Learned fusion (early-stopping split)", "Learned fusion, early-stopping split")):
    c = []
    for e in ("in-distribution", "pooled external"):
        for m in ("auc", "brier", "ece"): c.append(ms([fz(s, e, k, m) for s in seedsA]))
    rws.append(f"{lab} & " + " & ".join(c) + "\\\\")
    if k == "Learned fusion (cross-fitted)": rws.append("\\midrule")
w("v6_fusion.tex", "\\begin{tabular}{@{}lcccccc@{}}\\toprule\n & \\multicolumn{3}{c}{In distribution} & \\multicolumn{3}{c}{Pooled external}\\\\\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\nScore & ROC-AUC & Brier & ECE & ROC-AUC & Brier & ECE\\\\\\midrule\n" + "\n".join(rws) + "\n\\bottomrule\n\\end{tabular}")
for k, nm in (("Learned fusion (cross-fitted)", "fus_cf"), ("Learned fusion (early-stopping split)", "fus_va"), ("Isotonic (cross-fitted)", "iso_cf"), ("Isotonic (early-stopping split)", "iso_va"), ("Decision equation", "eq"), ("Model only", "mo")):
    for e, ek in (("in-distribution", "in"), ("pooled external", "ex")):
        NUM[f"{nm}_{ek}_auc"] = f"{np.mean([fz(s, e, k, 'auc') for s in seedsA]):.3f}"; NUM[f"{nm}_{ek}_ece"] = f"{np.mean([fz(s, e, k, 'ece') for s in seedsA]):.3f}"; NUM[f"{nm}_{ek}_brier"] = f"{np.mean([fz(s, e, k, 'brier') for s in seedsA]):.3f}"
coef = {k: np.array([A["runs"][s]["fusion"]["coef_cross_fitted"][k] for s in seedsA]) for k in A["runs"]["42"]["fusion"]["coef_cross_fitted"]}
NUM["coef_close"] = f"{coef['close_typo'].mean():+.2f}\\,$\\pm$\\,{coef['close_typo'].std(ddof=1):.2f}"
NUM["coef_cat"] = f"{coef['logit p_Cat'].mean():.2f}"; NUM["coef_xgb"] = f"{coef['logit p_XGB'].mean():.2f}"

# ============ explanations ============
fa = lambda k, kk: np.mean([A["runs"][s]["faithfulness"][k][kk] for s in seedsA])
NUM.update(faith_cat1=f"{fa('CatBoost / own SHAP', '1'):.2f}", faith_rnd1=f"{fa('CatBoost / random', '1'):.2f}", faith_cat3=f"{fa('CatBoost / own SHAP', '3'):.2f}",
           faith_rnd3=f"{fa('CatBoost / random', '3'):.2f}", faith_cat5=f"{fa('CatBoost / own SHAP', '5'):.2f}", faith_rnd5=f"{fa('CatBoost / random', '5'):.2f}",
           faith_vote3=f"{fa('Soft vote / averaged SHAP', '3'):.2f}", faith_vote_cat3=f"{fa('Soft vote / CatBoost SHAP', '3'):.2f}",
           agree_cx=pct(np.mean([A["runs"][s]["agreement"]["cat_xgb_identical_top3"] for s in seedsA])), agree_cv=pct(np.mean([A["runs"][s]["agreement"]["cat_vote_identical_top3"] for s in seedsA])),
           agree_cv1=pct(np.mean([A["runs"][s]["agreement"]["cat_vote_top1"] for s in seedsA])),
           reason05=pct(np.mean([A["runs"][s]["reasons"]["0.5"]["share_with_reason"] for s in seedsA])), reason025=pct(np.mean([A["runs"][s]["reasons"]["0.25"]["share_with_reason"] for s in seedsA])),
           reason05_n=f"{np.mean([A['runs'][s]['reasons']['0.5']['mean_n'] for s in seedsA]):.1f}", reason025_n=f"{np.mean([A['runs'][s]['reasons']['0.25']['mean_n'] for s in seedsA]):.1f}",
           stab_sp=f"{X3['stability']['spearman_pairs_mean']:.3f}", stab_sp_min=f"{X3['stability']['spearman_pairs_min']:.3f}", stab_jac=f"{X3['stability']['top10_jaccard_mean']:.2f}")
ks = ["1", "2", "3", "5", "10"]
frow = [f"{lab} & " + " & ".join(f"{fa(k, kk):.2f}" for kk in ks) + "\\\\" for k, lab in (("CatBoost / own SHAP", "CatBoost, TreeSHAP order"), ("CatBoost / random", "CatBoost, random order"),
        ("Soft vote / averaged SHAP", "Soft vote, averaged TreeSHAP"), ("Soft vote / random", "Soft vote, random order"))]
w("v6_faith.tex", "\\begin{tabular}{@{}lccccc@{}}\\toprule\nModel, deletion order & $k=1$ & 2 & 3 & 5 & 10\\\\\\midrule\n" + "\n".join(frow) + "\n\\bottomrule\n\\end{tabular}")

# ============ audit, brand on real data ============
au = B.get("audit")
if au:
    pn = au["pdb_n"]; fzn = au["fz_n"]; a = au["pdb"]; b = au["fz"]
    NUM.update(aud_pdb_brand=pct(a.get("brand_domain", 0) / pn), aud_pdb_crux=pct(a.get("crux_top10k_domain", 0) / pn), aud_pdb_host=pct(a.get("hosting_or_shortener", 0) / pn),
               aud_pdb_op_url=pct(a.get("url_in_openphish", 0) / pn), aud_pdb_op_dom=pct(a.get("domain_in_openphish", 0) / pn),
               aud_fz_url=pct(b.get("url_in_phishing_feeds", 0) / fzn), aud_fz_dom=pct(b.get("domain_in_phishing_feeds", 0) / fzn), aud_fz_bad=pct(b.get("also_labelled_bad_in_corpus", 0) / fzn),
               aud_fz_ip=pct(b.get("ip_host", 0) / fzn))
    br = B["brand_real"]; NUM.update(br_ph_dom=f"{br['phish_domains']:,}", br_lg_dom=f"{br['legit_domains']:,}",
        br_ph_rate=pct(sum(br['phish_flags'].values()) / br['phish_domains']), br_lg_rate=pct(sum(br['legit_flags'].values()) / br['legit_domains'], 2),
        br_ph_strong=pct((br['phish_flags'].get('homoglyph', 0) + br['phish_flags'].get('close_typo', 0)) / br['phish_domains']),
        br_lg_strong=pct((br['legit_flags'].get('homoglyph', 0) + br['legit_flags'].get('close_typo', 0)) / br['legit_domains'], 2))
    NUM["br_lg_examples"] = ", ".join(br["legit_examples"][:6]); NUM["br_ph_examples"] = ", ".join(br["phish_examples"][:6])

# ============ latency ============
if C:
    def lt(k): return C[k]["median"], C[k]["p95"]
    rr = []
    for k, lab in (("feature_extraction", "Feature extraction (incl.\\ brand analysis)"), ("inference_catboost_b1", "CatBoost inference, batch 1"), ("inference_vote_b1", "Soft vote inference, batch 1"),
                   ("inference_catboost_b32_per_url", "CatBoost inference, batch 32 (per URL)"), ("inference_catboost_b1024_per_url", "CatBoost inference, batch 1{,}024 (per URL)"),
                   ("shap_catboost_b1", "TreeSHAP, CatBoost"), ("shap_vote_b1", "TreeSHAP, both learners"), ("assess_url_offline_explained", "Explained quick verdict (service code)"),
                   ("http_api_quick", "Local HTTP interface, quick verdict"), ("extension_quick_verdict", "Chrome extension, quick verdict to badge")):
        if k in C and "median" in C[k]:
            m_, p_ = lt(k); rr.append(f"{lab} & {m_:.3f} & {p_:.3f}\\\\")
    rr.append("\\midrule")
    rr.append(f"Model size on disk (CatBoost / XGBoost) & \\multicolumn{{2}}{{c}}{{{C['model_size_kb']['catboost']:.0f} / {C['model_size_kb']['xgboost']:.0f}\\,KB}}\\\\")
    rr.append(f"Peak resident memory of the service & \\multicolumn{{2}}{{c}}{{{C['peak_rss_mb_service']:.0f}\\,MB}}\\\\")
    w("v6_latency.tex", "\\begin{tabular}{@{}lcc@{}}\\toprule\nStep (one URL unless stated) & Median (ms) & 95th pct.\\ (ms)\\\\\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}")
    for k in C:
        if isinstance(C[k], dict) and "median" in C[k]: NUM[f"lat_{k}"] = f"{C[k]['median']:.2f}"; NUM[f"lat_{k}_p95"] = f"{C[k]['p95']:.2f}"
    NUM["peak_rss"] = f"{C['peak_rss_mb_service']:.0f}"

import re as _re
for k_ in list(NUM):
    if k_ != "tc_p" and _re.search(r"(^p_|_p$)", k_) and isinstance(NUM[k_], str) and not NUM[k_].startswith("$<$"): NUM[k_] = "$=$" + NUM[k_]
json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1)
print(len(NUM), "numbers; tables written to", OUT)

# ============ worked examples ============
if D.get("worked_examples"):
    def esc(t): return t.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")
    rr = []
    for e in D["worked_examples"]:
        band = "low" if e["R"] <= 30 else "medium" if e["R"] <= 60 else "high" if e["R"] <= 80 else "critical"
        sig = "; ".join(esc(s.rstrip(".")) for s in e["signals"]) or "none"
        top = ", ".join(f"\\tx{{{esc(n)}}}~(+{v:.2f})" for n, v in e["top_shap"][:3]) or "none above 0.25"
        url = e["url"].split("://", 1)[1]
        rr.append(f"{{\\footnotesize\\nolinkurl{{{url}}}}} & {e['p']:.3f} & {e['evidence']} & {e['kappa']:.2f} & {e['R']} ({band}) & {sig} & {top}\\\\")
    w("v6_examples.tex", "\\begin{tabular}{@{}>{\\raggedright}p{3.4cm}cccp{1.5cm}>{\\raggedright}p{5.4cm}>{\\raggedright\\arraybackslash}p{4.4cm}@{}}\\toprule\nInput & $p$ & Evid. & $\\kappa$ & $R$ & Rule evidence & Largest learned contributions\\\\\\midrule\n" + "\n".join(rr) + "\n\\bottomrule\n\\end{tabular}")
    json.dump(NUM, open(OUT / "numbers.json", "w"), indent=1)
