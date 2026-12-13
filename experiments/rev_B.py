#!/usr/bin/env python3
"""Major-revision experiments on external and time-stamped data (ten seeds).
  B1  cross-source evaluation of T1/T2/T3 with an enlarged OpenPhish set (URLs first seen in November 2026) and Wilson intervals
  B2  time-aware evaluation: detection of OpenPhish URLs by the month in which they first appeared (Oct. 2024 - Nov. 2026)
  B3  chronological split inside one time-stamped feed: train on OpenPhish URLs first seen before July 2025, test on later months
  B4  the construction shortcut on a natural test set (raw phishing URLs vs. real legitimate URLs with real paths)
  B5  a form-matched protocol: classes matched on host length, top-level suffix and the "www." prefix
  B6  the trusted-domain discount on phishing hosted on trusted (popular) domains
  B7  automated label audit of Phishing.Database and of the legitimate class of the malicious-URL corpus
  B8  brand module on real data: flag rates on independent phishing domains and on legitimate CrUX origins
Run:  EXT=/tmp/ds python experiments/rev_B.py  -> results/rev_B.json"""
import collections, csv, random, time
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_common import pg, H

OUT = Path(__file__).resolve().parents[1] / "results" / "rev_B.json"
R = load(OUT, {"seeds": SEEDS, "runs": {}})
S = load_external()
OPH = S["op_hist"]
by_month = collections.defaultdict(list)
for u, d in OPH.items():
    by_month[d[:7]].append(u)
MONTHS = sorted(m for m in by_month if m <= "2026-11")
LINES = pdb_lines()
OPENDNS = [d for d in pg._read_lines(pg.CACHE / "opendns-top-domains.txt") if re.fullmatch(r"[a-z0-9.\-]+\.[a-z]{2,}", d)]

def build(cfg, seed):
    rng = random.Random(seed)
    base = [(it, y) for it, y in t1_items(seed)]
    if cfg == "T1":
        return base
    if cfg == "T2":
        ph = [b for b in base if b[1] == 1]; lg = [b for b in base if b[1] == 0]; rng.shuffle(lg)
        return ph + lg[:N // 2] + [(it, 0) for it in capped(S["fz_good"], rng, N // 2)]
    if cfg == "T3":
        return [(it, 1) for it in capped(LINES, rng, N)] + [(it, 0) for it in capped(S["fz_good"], rng, N)]

def rate(model, its):
    if not its: return None
    Z = np.stack([it[2] for it in its]); p = model(Z)
    return int((p >= 0.5).sum()), len(its), p

t0 = time.time()
for seed in SEEDS:
    for cfg in ("T1", "T2", "T3"):
        key = f"{cfg}_{seed}"
        if key in R["runs"]:
            continue
        print(key, round(time.time() - t0), flush=True)
        data = build(cfg, seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
        X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed)
        cat, xg = fit_pair(X[tr], y[tr], X[va], y[va], seed)
        vote = lambda Z: (cat.predict_proba(Z)[:, 1] + xg.predict_proba(Z)[:, 1]) / 2
        train_dom = set(groups[tr]) | set(groups[va]); rng = random.Random(1000 + seed)
        ext = lambda u, n: capped(u, rng, n, exclude=train_dom)
        run = {"in_dist": metrics(y[te], vote(X[te]))}
        sets = {"OpenPhish feed 30 Nov. 2026": (S["op_feed"], 1000, 1), "OpenPhish Nov. 2026 (enlarged)": (by_month["2026-11"], 3000, 1),
                "Sahingoz phishing": (S["pdd_phish"], 3000, 1), "Sahingoz legitimate": (S["pdd_legit"], 3000, 0),
                "Malicious-URL corpus legitimate": (S["fz_good"], 3000, 0), "CrUX popular": (S["crux_pop"], 1000, 0), "CrUX long tail": (S["crux_tail"], 3000, 0)}
        run["external"] = {}
        for nm, (pool, n, lab) in sets.items():
            k, m, _ = rate(vote, ext(pool, n)); run["external"][nm] = {"k": k, "n": m, "label": lab}
        # ---- B2 detection by month of first appearance (T1 and T3)
        if cfg in ("T1", "T3"):
            run["monthly"] = {}
            for mo in MONTHS:
                its = ext(by_month[mo], 1500)
                if its:
                    k, m, _ = rate(vote, its); run["monthly"][mo] = {"k": k, "n": m}
        if cfg == "T1":
            # ---- B6 trusted-domain discount on phishing hosted on trusted domains
            trusted_set = set(groups[tr][y[tr] == 0]) | set(pg.BRAND_DOMAINS)
            deploy_trusted = set(OPENDNS[:10000]) | set(pg.BRAND_DOMAINS)       # the deployed service trusts every legitimate training domain
            pool = [u for u in set(LINES[::3]) | set(OPH)]
            rng2 = random.Random(7 + seed); rng2.shuffle(pool); hit = []
            for u in pool:
                try: reg = pg.parse_url(u)["registered"]
                except Exception: continue
                if reg in deploy_trusted:
                    it = parse_one(u)
                    if it is not None and not it[5]["hosting_platform"] and not it[5]["shortener"]:
                        hit.append(it)
                if len(hit) >= 2000: break
            Z = np.stack([it[2] for it in hit]); pb = vote(Z)
            pts = [[s["points"] for s in pg.typo_signals(it[3], it[4])] for it in hit]
            Rt = np.array([pg.combine_score(float(p), q, True, False)[0] for p, q in zip(pb, pts)])
            Rn = np.array([pg.combine_score(float(p), q, False, False)[0] for p, q in zip(pb, pts)])
            run["trusted_compromised"] = {"n": len(hit), "n_domains": len({it[1] for it in hit}),
                                          "with_discount": {"R>60": float((Rt > 60).mean()), "R>30": float((Rt > 30).mean())},
                                          "without_discount": {"R>60": float((Rn > 60).mean()), "R>30": float((Rn > 30).mean())},
                                          "p>=0.5": float((pb >= 0.5).mean()), "override_share": float(np.mean([min(sum(q), 55) >= 25 for q in pts]))}
            # ---- B4 shortcut on a natural test set
            rng3 = random.Random(seed); lines = list(LINES); rng3.shuffle(lines); cnt = {}; naive_ph = []
            for l in lines:
                it = parse_one(l)
                if it is None or cnt.get(it[1], 0) >= 12: continue
                cnt[it[1]] = cnt.get(it[1], 0) + 1; naive_ph.append(it)
                if len(naive_ph) >= N: break
            naive_lg = parse_all(["https://" + d for d in OPENDNS[:N]])
            NI = naive_ph + naive_lg; ny = np.array([1] * len(naive_ph) + [0] * len(naive_lg)); NX = np.stack([it[2] for it in NI])
            ng = np.array([it[1] for it in NI]); te_dom = set(groups[te]); mte = np.array([g in te_dom for g in ng])
            m_naive = new_xgb(seed, n=300, early=False).fit(NX[~mte], ny[~mte])
            m_neutral = new_xgb(seed, n=300, early=False).fit(X[np.array([g not in te_dom for g in groups])], y[np.array([g not in te_dom for g in groups])])
            all_train = set(ng[~mte]) | set(groups[np.array([g not in te_dom for g in groups])])
            nat_ph = [it for it, l in zip(NI, ny) if l == 1 and it[1] in te_dom]
            nat_lg = capped(S["pdd_legit"], random.Random(2000 + seed), len(nat_ph), exclude=all_train)
            nat_lg2 = capped(S["fz_good"], random.Random(3000 + seed), len(nat_ph), exclude=all_train)
            run["natural_shortcut"] = {}
            for tname, lg in (("Sahingoz legitimate", nat_lg), ("Malicious-URL corpus legitimate", nat_lg2)):
                Zt = np.stack([it[2] for it in nat_ph + lg]); yt = np.array([1] * len(nat_ph) + [0] * len(lg))
                run["natural_shortcut"][tname] = {"naive": metrics(yt, m_naive.predict_proba(Zt)[:, 1]), "path-neutral": metrics(yt, m_neutral.predict_proba(Zt)[:, 1]), "n": len(yt)}
            # ---- B5 form-matched protocol
            def cell(it):
                h = it[3]["host"]; www = h.startswith("www.")
                return (min((len(h) - (4 if www else 0)) // 3, 15), it[3]["suffix"].split(".")[-1], www)
            cells = collections.defaultdict(lambda: [[], []])
            for i, (it, l) in enumerate(zip(items, y)): cells[cell(it)][l].append(i)
            rng4 = random.Random(seed); keep = []
            for c, (l0, l1) in cells.items():
                k = min(len(l0), len(l1)); rng4.shuffle(l0); rng4.shuffle(l1); keep += l0[:k] + l1[:k]
            keep = np.array(sorted(keep)); Xm, ym, gm = X[keep], y[keep], groups[keep]; im = [items[i] for i in keep]
            mtr, mva, mte2 = gsplit(gm, ym, seed)
            c2, x2 = fit_pair(Xm[mtr], ym[mtr], Xm[mva], ym[mva], seed)
            mv = lambda Z: (c2.predict_proba(Z)[:, 1] + x2.predict_proba(Z)[:, 1]) / 2
            ph_te = [im[i] for i in mte2 if ym[i] == 1]
            def edited(its):
                out = []
                for it in its:
                    u = it[0]
                    if "://www." in u: out.append(it); continue
                    e = parse_one(u.replace("://", "://www.", 1)); out.append(e if e is not None else it)
                return out
            Zw = np.stack([it[2] for it in edited(ph_te)])
            L = np.array([len(it[0]) for it in im]); hl = Xm[:, H.index("host_len")]
            mdom = set(gm[mtr]) | set(gm[mva]); rng5 = random.Random(4000 + seed)
            run["matched"] = {"n": int(len(keep)), "in_dist": metrics(ym[mte2], mv(Xm[mte2])), "recall_www": float((mv(Zw) >= .5).mean()),
                              "recall_unedited": float((mv(np.stack([it[2] for it in ph_te])) >= .5).mean()),
                              "mean_len": [float(L[ym == 1].mean()), float(L[ym == 0].mean())], "mean_host_len": [float(hl[ym == 1].mean()), float(hl[ym == 0].mean())],
                              "https": [float(np.mean([it[0].lower().startswith("https") for it, l in zip(im, ym) if l == 1])), float(np.mean([it[0].lower().startswith("https") for it, l in zip(im, ym) if l == 0]))],
                              "external": {}}
            for nm, (pool, n, lab) in (("OpenPhish Nov. 2026 (enlarged)", (by_month["2026-11"], 3000, 1)), ("Sahingoz phishing", (S["pdd_phish"], 3000, 1)),
                                       ("Sahingoz legitimate", (S["pdd_legit"], 3000, 0)), ("Malicious-URL corpus legitimate", (S["fz_good"], 3000, 0)),
                                       ("CrUX popular", (S["crux_pop"], 1000, 0)), ("CrUX long tail", (S["crux_tail"], 3000, 0))):
                k, m, _ = rate(mv, capped(pool, rng5, n, exclude=mdom)); run["matched"]["external"][nm] = {"k": k, "n": m}
            # ---- B3 chronological split inside OpenPhish (phishing) with the T1 legitimate class
            early = [u for u, d in OPH.items() if d < "2025-07-01"]
            lg_idx = np.where(y == 0)[0]; lg_tr = [i for i in lg_idx if i in set(tr) | set(va)]; lg_te = [i for i in lg_idx if i in set(te)]
            lg_tr_dom = set(groups[lg_tr])
            rng6 = random.Random(5000 + seed)
            ph_early = capped(early, rng6, len(lg_tr), exclude=lg_tr_dom)
            early_dom = {it[1] for it in ph_early}
            Xc = np.vstack([np.stack([it[2] for it in ph_early]), X[lg_tr]]); yc = np.array([1] * len(ph_early) + [0] * len(lg_tr))
            gc = np.array([it[1] for it in ph_early] + list(groups[lg_tr]))
            a_tr, a_va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(Xc, yc, gc))
            c3, x3 = fit_pair(Xc[a_tr], yc[a_tr], Xc[a_va], yc[a_va], seed)
            cv = lambda Z: (c3.predict_proba(Z)[:, 1] + x3.predict_proba(Z)[:, 1]) / 2
            chrono = {"n_train_phish": len(ph_early), "legit_test_fpr": float((cv(X[lg_te]) >= .5).mean()), "by_quarter": {}}
            # random (time-mixed) control: same size, phishing drawn from all months <= Nov 2026
            allm = [u for u, d in OPH.items() if d <= "2026-11-30"]
            ph_mix = capped(allm, random.Random(6000 + seed), len(lg_tr), exclude=lg_tr_dom); mix_dom = {it[1] for it in ph_mix}
            Xr = np.vstack([np.stack([it[2] for it in ph_mix]), X[lg_tr]]); gr = np.array([it[1] for it in ph_mix] + list(groups[lg_tr]))
            b_tr, b_va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(Xr, yc, gr))
            c4, x4 = fit_pair(Xr[b_tr], yc[b_tr], Xr[b_va], yc[b_va], seed)
            rv = lambda Z: (c4.predict_proba(Z)[:, 1] + x4.predict_proba(Z)[:, 1]) / 2
            chrono["random_legit_test_fpr"] = float((rv(X[lg_te]) >= .5).mean())
            quarters = collections.defaultdict(list)
            for u, d in OPH.items():
                if "2025-07-01" <= d <= "2026-11-30":
                    q = f"{d[:4]}-Q{(int(d[5:7]) - 1) // 3 + 1}"; quarters[q].append(u)
            for q in sorted(quarters):
                its = capped(quarters[q], random.Random(7000 + seed), 1500, exclude=early_dom | mix_dom | lg_tr_dom)
                Z = np.stack([it[2] for it in its])
                chrono["by_quarter"][q] = {"n": len(its), "tpr_chronological": float((cv(Z) >= .5).mean()), "tpr_time_mixed": float((rv(Z) >= .5).mean())}
            run["chronological"] = chrono
        R["runs"][key] = run; save(R, OUT)

# ---- B7 automated label audit and B8 brand module on real data (seed-independent)
if "audit" not in R:
    rng = random.Random(0)
    crux_top = {pg.parse_url(o)["registered"] for o in S["crux_pop"]}
    op_regs = set(); op_urls = set(OPH)
    for u in OPH:
        try: op_regs.add(pg.parse_url(u)["registered"])
        except Exception: pass
    pdb_s = rng.sample(LINES, 2000); a = collections.Counter(); rows = []
    for u in pdb_s:
        try: p = pg.parse_url(u)
        except Exception: a["unparsable"] += 1; continue
        f = pg.url_features(p)
        flags = {"brand_domain": p["registered"] in pg.BRAND_DOMAINS, "crux_top10k_domain": p["registered"] in crux_top,
                 "hosting_or_shortener": bool(f["hosting_platform"] or f["shortener"]), "url_in_openphish": u in op_urls, "domain_in_openphish": p["registered"] in op_regs}
        for k, v in flags.items(): a[k] += int(v)
        rows.append([u] + [int(v) for v in flags.values()])
    pdb_bad = set(LINES); fz_bad = set(S["fz_bad"])
    def norm(u): return re.sub(r"^https?://(www\.)?", "", u.lower()).rstrip("/")
    pdb_norm = {norm(u) for u in LINES} | {norm(u) for u in OPH}
    fz_s = rng.sample(S["fz_good"], 2000); b = collections.Counter(); rows2 = []
    pdb_regs = set()
    for u in LINES[::5]:
        try: pdb_regs.add(pg.parse_url(u)["registered"])
        except Exception: pass
    for u in fz_s:
        try: p = pg.parse_url(u)
        except Exception: b["unparsable"] += 1; continue
        flags = {"url_in_phishing_feeds": norm(u) in pdb_norm, "domain_in_phishing_feeds": p["registered"] in (pdb_regs | op_regs) and p["registered"] not in crux_top,
                 "also_labelled_bad_in_corpus": u in fz_bad, "ip_host": bool(p["is_ip"])}
        for k, v in flags.items(): b[k] += int(v)
        rows2.append([u] + [int(v) for v in flags.values()])
    R["audit"] = {"pdb": dict(a), "pdb_n": len(pdb_s), "fz": dict(b), "fz_n": len(fz_s)}
    out = Path(__file__).resolve().parents[1] / "results"
    with open(out / "audit_phishing_database_sample.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["url", "brand_domain", "crux_top10k_domain", "hosting_or_shortener", "url_in_openphish", "domain_in_openphish", "manual_label"])
        for r in rows[:300]: w.writerow(r + [""])
    with open(out / "audit_malicious_url_corpus_legit_sample.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["url", "url_in_phishing_feeds", "domain_in_phishing_feeds", "also_labelled_bad_in_corpus", "ip_host", "manual_label"])
        for r in rows2[:300]: w.writerow(r + [""])
    # B8 brand module on real data: distinct registered domains
    def flag(p):
        t = pg.typo_analysis(p)
        if t["is_brand"]: return None
        for k in ("homoglyph", "close_typo", "brand_in_sub", "brand_in_label", "same_label_other_tld"):
            if t[k]: return k
        return None
    ph_dom = {}
    for u in random.Random(1).sample(list(OPH), 60000):
        try: p = pg.parse_url(u)
        except Exception: continue
        ph_dom.setdefault(p["registered"], p)
    lg_dom = {}
    for o in S["crux_pop"] + random.Random(2).sample(S["crux_tail"], 20000):
        try: p = pg.parse_url(o)
        except Exception: continue
        lg_dom.setdefault(p["registered"], p)
    fp = collections.Counter(flag(p) for p in ph_dom.values()); fl = collections.Counter(flag(p) for p in lg_dom.values())
    R["brand_real"] = {"phish_domains": len(ph_dom), "phish_flags": {k: v for k, v in fp.items() if k}, "legit_domains": len(lg_dom), "legit_flags": {k: v for k, v in fl.items() if k},
                       "legit_examples": sorted([d for d, p in lg_dom.items() if flag(p) in ("homoglyph", "close_typo")])[:25],
                       "phish_examples": sorted([d for d, p in ph_dom.items() if flag(p) in ("homoglyph", "close_typo")])[:25]}
    save(R, OUT)
print("done", round(time.time() - t0), flush=True)
