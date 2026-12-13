# PhishGuard

[![tests](https://github.com/Arockia007-create/phishguard/actions/workflows/tests.yml/badge.svg)](https://github.com/Arockia007-create/phishguard/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Models](https://img.shields.io/badge/models-CatBoost%20%2B%20XGBoost-orange)
![Explainability](https://img.shields.io/badge/XAI-TreeSHAP-purple)

**Explainable multi-modal phishing risk assessment with CatBoost–XGBoost ensembles**

PhishGuard scores URLs, live websites and e-mails on a 0–100 risk scale and explains every verdict in plain language. It runs entirely on your own computer: no address you check is sent to a third-party service.

M.Tech (Cyber Security) project, Karunya Institute of Technology and Sciences, Coimbatore, India.
Authors: Arockia Joshwa V., J. A. M. Rexie, Hepzibah A. Christinal.

![PhishGuard flags a look-alike PayPal address and explains why](docs/dashboard.png)

## How it works

![PhishGuard pipeline](docs/architecture.svg)


| Stage | What it does |
|---|---|
| Normalisation | Cleans the input, converts internationalised names to punycode, finds the registered domain |
| Brand analysis | Detects look-alike and typo-squatted brand names (optimal string alignment distance, homoglyph mapping) and suggests the real site |
| Lexical features | 43 URL features: lengths, host structure, entropy, keywords, typo-squatting |
| Learned model | Soft vote of CatBoost and XGBoost |
| Live evidence | DNS, TLS certificate, domain age (RDAP) and page analysis, with private addresses never contacted |
| Decision layer | `R = clip(κ · (100·p + min(55, Σ evidence points)))`, mapped to Low / Medium / High / Critical |
| Explanations | TreeSHAP reasons for users and a detailed analyst view |
| E-mail branch | SPF/DKIM/DMARC, sender-header and content checks, embedded links scored by the URL model |
| Delivery | Local Flask service, web dashboard and a Chrome (Manifest V3) extension |

## Key results (ten seeds, domain-disjoint splits; manuscript v6)

| Measure | Value |
|---|---|
| CatBoost (deployed model) F1 / ROC-AUC | 0.814 / 0.905 |
| Naive construction: own test → path-neutral test → natural test | 97.4% → 50.6% → 47.8% accuracy |
| Form-matched protocol (host length, suffix, "www." matched) | ROC-AUC 0.906 → 0.759 |
| False alarms on independent legitimate sources | 24.1–50.7% |
| OpenPhish URLs first seen Nov. 2026 (≈3,000 per seed) | 78.5% detected (95% CI 77.0–80.0%) |
| 417,872 time-stamped OpenPhish URLs, Oct. 2024 – Nov. 2026 | 75.5–86.2% per month, no trend |
| Recall at a 1% false-positive rate | 0.508 |
| Explained quick verdict (median, service code) | 5.6 ms |

Nine learners (including a soft vote, a character CNN and a character transformer) lead to the same conclusions. Use the model as decision support, not for automatic blocking.

### Changes in v2.0.0
- The deployed model is CatBoost alone (`PHISHGUARD_STRATEGY=soft_vote` restores the vote), so TreeSHAP explains exactly the shown probability.
- Only protected brand domains receive the trusted-domain discount (`PHISHGUARD_TRUST_TRAINING_DOMAINS=1` restores the old rule, which hid most phishing on popular domains).
- Revision experiments: `experiments/rev_A.py` … `rev_D_predictions.py`, tables and figures with `make_tables.py` / `make_figures.py`; raw per-seed predictions in `results/predictions/`; label-audit samples in `results/audit_*.csv`.

### Reproducing the revision
```bash
pip install -r requirements-lock.txt        # exact versions (CPU)
bash scripts/fetch_data.sh /tmp/ds          # pinned sources, hashes checked
cd experiments
EXT=/tmp/ds python rev_A.py && EXT=/tmp/ds python rev_B.py && EXT=/tmp/ds python rev_D_predictions.py && EXT=/tmp/ds python rev_C_latency.py
python make_tables.py ../paper_tables && python make_figures.py ../paper_fig
```

## Quick start

```bash
pip install -r requirements.txt
python phishguard.py          # trains the models on first run, then opens the dashboard on localhost
```

### Chrome extension
1. Start `python phishguard.py`.
2. Open `chrome://extensions`, enable **Developer mode**, click **Load unpacked** and select the `extension/` folder.

### Tests
```bash
python tests/test_scoring.py   # 8,062 checks of the decision equation
```

## Repository layout

```
phishguard.py        complete system (features, models, decision layer, explanations, live checks, e-mail, web service)
extension/           Chrome Manifest V3 extension
experiments/         scripts that regenerate every table in the paper
results/             result files reported in the paper
data/                the 20,000-URL training data set (seed 42)
tests/               unit tests of the decision equation
```

## Reproducing the paper

Run the experiment scripts from the repository root:

```bash
export PYTHONPATH=.
python experiments/paper_experiments.py
python experiments/extra_experiments.py
python experiments/extra_experiments2.py cnn        # character CNN needs PyTorch
python experiments/extra_experiments3.py
```

The cross-source and e-mail experiments use public data sets:

```bash
mkdir -p ext && cd ext
git clone https://github.com/ebubekirbbr/pdd
git clone https://github.com/faizann24/Using-machine-learning-to-detect-malicious-URLs
git clone https://github.com/openphish/public_feed openphish
git clone https://github.com/rf-peixoto/phishing_pot
curl -L -o crux.csv.gz https://raw.githubusercontent.com/zakird/crux-top-lists/main/data/global/current.csv.gz
mkdir -p sa && cd sa && npm pack @stdlib/datasets-spam-assassin && tar xzf *.tgz && cd ../..
EXT=ext python experiments/extra_experiments4.py
EXT=ext python experiments/extra_experiments5_email.py
EXT=ext python experiments/extra_experiments6_shift.py
```

`experiments/live_validation.py` validates the live-evidence layer on fresh sites and needs open Internet access. It contacts live phishing sites, so run it only inside a virtual machine. `experiments/email_validation_local.py` evaluates the e-mail branch on your own recent legitimate e-mail and writes only aggregate numbers.

## Data and licences

The training data come from the public Phishing.Database list (commit bd042bb) and the OpenDNS top-domains list. Third-party data sets keep their own licences; Phishing Pot is CC BY-NC 4.0.

Code is released under the MIT License (see `LICENSE`).

## Citation

A journal manuscript describing this work is in preparation. An earlier conference version was submitted to PCES 2026 (paper ID 823).

If you use PhishGuard in your work, please cite it using the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a **Cite this repository** button on the right of the page).
