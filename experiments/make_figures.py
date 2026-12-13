#!/usr/bin/env python3
"""Draws the manuscript figures from the result files (results/*.json) into OUT (default: ../paper/fig)."""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else RES.parent / "paper_fig"); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "axes.titlesize": 8, "legend.fontsize": 7, "axes.labelsize": 8})
BLUE, GREY, DARK, BROWN, GREEN = "#1f6fc5", "#9a9a9a", "#4a4a4a", "#7a4a1e", "#2e7d32"
J = lambda f: json.load(open(RES / f))
A = J("rev_A.json"); B = J("rev_B.json"); EE = J("rev_E.json"); D = J("rev_D.json"); P = J("results.json"); X = J("results_extra.json")
SEEDS = [str(s) for s in range(42, 52)]

# ---- Fig. ROC (seed 42)
roc = A["runs"]["42"]["roc"]; roc_old = P["runs"]["42"]["roc"]
fig, ax = plt.subplots(figsize=(3.45, 3.0))
styles = [("CatBoost", roc["CatBoost"], dict(color=BLUE, lw=1.8)),
          ("Soft vote", roc["Soft vote"], dict(color=DARK, lw=1.0, ls="--")),
          ("Character CNN", roc["Character CNN"], dict(color=GREEN, lw=1.0, ls="-.")),
          ("Random Forest", roc_old["Random Forest"], dict(color=GREY, lw=1.0, ls="-.")),
          ("Char n-gram TF-IDF + LR", roc_old["Char n-gram TF-IDF + LR"], dict(color="#c48a3a", lw=1.0, ls=":"))]
from sklearn.metrics import auc as _auc
for nm, r, st in styles:
    a = r.get("auc", _auc(r["fpr"], r["tpr"]))
    if nm in ("Random Forest", "Char n-gram TF-IDF + LR"):
        a = P["runs"]["42"]["models"][nm]["roc_auc"]
    ax.plot(r["fpr"], r["tpr"], label=f"{nm} ({a:.3f})", **st)
ax.plot([0, 1], [0, 1], color="#cccccc", lw=0.7)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
ax.legend(title="Model (ROC-AUC on seed 42)", title_fontsize=6.5, loc="lower right", frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig2.png"); plt.close(fig)

# ---- Fig. SHAP ranking of the deployed CatBoost model (full seed-42 test set)
rk = D["shap_catboost_full_test"]["ranking"][:12][::-1]
fig, ax = plt.subplots(figsize=(3.45, 2.7))
ax.barh([r[0] for r in rk], [r[1] for r in rk], color=BLUE, height=0.65)
ax.set_xlabel(r"Mean $|\phi_j|$ (log-odds)"); ax.tick_params(axis="y", labelsize=6.5)
for lab in ax.get_yticklabels(): lab.set_family("monospace")
fig.tight_layout(); fig.savefig(OUT / "fig3.png"); plt.close(fig)

# ---- Fig. reliability, learning curve, loss curves
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.35))
rel = D["reliability_catboost"]; ax = axs[0]
ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.8, ls="--")
ax.plot([r["mean_p"] for r in rel], [r["frac"] for r in rel], "o-", color=BLUE, ms=3, lw=1.2)
for r in rel: ax.annotate(f"{r['n']}", (r["mean_p"], r["frac"]), textcoords="offset points", xytext=(4, -9), fontsize=5.5, color="#555")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed phishing fraction"); ax.set_title("(a) Reliability, CatBoost, seed 42")
ax = axs[1]; frs = ["0.1", "0.25", "0.5", "1.0"]; sE = [s for s in SEEDS if s in EE["runs"]]
n = [np.mean([EE["runs"][s]["T1"]["learning_curve"][f]["n_train"] for s in sE]) for f in frs]
m = [np.mean([EE["runs"][s]["T1"]["learning_curve"][f]["f1"] for s in sE]) for f in frs]
sd = [np.std([EE["runs"][s]["T1"]["learning_curve"][f]["f1"] for s in sE], ddof=1) for f in frs]
ax.errorbar(n, m, yerr=sd, fmt="o-", color=BLUE, ms=3, lw=1.2, capsize=2)
ax.set_xscale("log"); ax.set_xticks(n); ax.set_xticklabels([f"{int(round(v)):,}" for v in n], fontsize=6)
ax.minorticks_off(); ax.set_xlabel("Training URLs (domain-grouped subsample)"); ax.set_ylabel("Test F1 (mean ± SD, ten seeds)")
ax.set_title("(b) Learning curve, CatBoost")
ax = axs[2]; c = A["runs"]["42"]["curves"]
ax.plot(c["CatBoost"]["train"], color=BLUE, lw=1.0, label="CatBoost train"); ax.plot(c["CatBoost"]["val"], color=BLUE, lw=1.0, ls="--", label="CatBoost val.")
ax.plot(c["XGBoost"]["train"], color=GREY, lw=1.0, label="XGBoost train"); ax.plot(c["XGBoost"]["val"], color=GREY, lw=1.0, ls="--", label="XGBoost val.")
bi = A["runs"]["42"]["best_iter"]
ax.axvline(bi["CatBoost"], color=BLUE, lw=0.6, ls=":"); ax.axvline(bi["XGBoost"], color=GREY, lw=0.6, ls=":")
ax.set_xlabel("Boosting round"); ax.set_ylabel("Log-loss"); ax.set_title("(c) Loss curves, seed 42"); ax.legend(frameon=False, fontsize=5.5)
fig.tight_layout(); fig.savefig(OUT / "fig4.png"); plt.close(fig)

# ---- Fig. neural loss curves (CNN, transformer)
fig, ax = plt.subplots(figsize=(3.45, 2.2))
HH = J("rev_H.json") if (RES / "rev_H.json").exists() else None
for key, nm, col in (("cnn_curve", "Character CNN", GREEN), ("transformer_curve", "Character transformer", BROWN)):
    cv = HH["runs"]["42"]["curve"] if (key == "transformer_curve" and HH and "42" in HH["runs"]) else A["runs"]["42"][key]
    if key == "transformer_curve" and HH and "42" in HH["runs"]: ax.axvline(HH["runs"]["42"]["best_epoch"], color=col, lw=0.6, ls=":")
    ax.plot([e["epoch"] for e in cv], [e["train_loss"] for e in cv], "o-", color=col, ms=2.5, lw=1.0, label=f"{nm}, train")
    ax.plot([e["epoch"] for e in cv], [e["val_loss"] for e in cv], "s--", color=col, ms=2.5, lw=1.0, label=f"{nm}, val.")
ax.set_xlabel("Epoch"); ax.set_ylabel("Log-loss"); ax.legend(frameon=False, fontsize=5.5)
fig.tight_layout(); fig.savefig(OUT / "fig5.png"); plt.close(fig)

# ---- Fig. detection by month of first appearance in OpenPhish (T1 and T3)
fig, ax = plt.subplots(figsize=(3.45, 2.3))
sE = [s for s in SEEDS if s in EE["runs"]]; months = sorted(EE["runs"][sE[0]]["T1"]["monthly"])
for cfg, col, nm in (("T1", BLUE, "T1 (path-neutral)"), ("T3", BROWN, "T3 (real vs. real)")):
    vals = np.array([[EE["runs"][s][cfg]["monthly"][m]["CatBoost"][0] / EE["runs"][s][cfg]["monthly"][m]["CatBoost"][1] for m in months] for s in sE])
    mu, sdv = vals.mean(0), vals.std(0, ddof=1)
    x = np.arange(len(months)); ax.plot(x, mu, color=col, lw=1.2, label=nm); ax.fill_between(x, mu - sdv, mu + sdv, color=col, alpha=0.18, lw=0)
snap = months.index("2025-12"); ax.axvline(snap, color="#666", lw=0.7, ls="--"); ax.text(snap + 0.3, 0.70, "training\nsnapshot", fontsize=5.5, color="#444")
ax.set_xticks(range(0, len(months), 3)); ax.set_xticklabels([months[i] for i in range(0, len(months), 3)], rotation=45, fontsize=5.5)
ax.set_ylim(0.4, 1.02); ax.set_ylabel("TPR (mean ± SD, ten seeds)"); ax.set_xlabel("Month of first appearance in OpenPhish"); ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "fig7.png"); plt.close(fig)
print("figures written to", OUT)
