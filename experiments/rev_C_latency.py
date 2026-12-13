#!/usr/bin/env python3
"""Latency and resource benchmark (major revision). Procedure:
  * models: CatBoost and XGBoost trained on seed 42 of the path-neutral protocol (same settings as the manuscript);
  * single process, 2 CPU threads; 200 warm-up calls, then 2,000 timed calls (one URL each) or 300 timed batches;
  * per-call wall time with time.perf_counter_ns; median, 95th percentile, mean and SD reported;
  * peak resident memory of a separate process that loads the deployed service and scores 1,000 URLs (ru_maxrss);
  * model size on disk; end-to-end latency of the local HTTP API and of the Chrome extension's quick verdict
    (service worker -> API -> badge), measured in Chromium with the unpacked extension loaded.
Run:  EXT=/tmp/ds python experiments/rev_C_latency.py  -> results/rev_C.json"""
import json, os, resource, statistics, subprocess, sys, tempfile, time
import numpy as np
from rev_common import *                                     # noqa: F401,F403
from rev_common import pg
from catboost import Pool
import xgboost as xgb_lib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rev_C.json"

def stats_ms(ns):
    a = np.array(ns) / 1e6
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "mean": float(a.mean()), "sd": float(a.std(ddof=1)), "n": int(len(a))}

def bench(fn, args_list, warm=200, warm_list=None):
    """warm-up on separate inputs (warm_list), so that no timed input has been seen before (caches stay cold for it)"""
    for a in (warm_list if warm_list is not None else args_list)[:warm]:
        fn(a)
    out = []
    for a in args_list:
        t = time.perf_counter_ns(); fn(a); out.append(time.perf_counter_ns() - t)
    return stats_ms(out)

seed = 42
data = t1_items(seed); items = [d[0] for d in data]; y = np.array([d[1] for d in data]); groups = np.array([it[1] for it in items])
X = np.stack([it[2] for it in items]); tr, va, te = gsplit(groups, y, seed)
cat, xg = fit_pair(X[tr], y[tr], X[va], y[va], seed)
urls_all = [items[i][0] for i in te]; urls = urls_all[:2000]; Xs = X[te][:2000]
warm_urls = [items[i][0] for i in tr][:300]                  # warm-up inputs, never timed
pg._label_scan.cache_clear()
R = {"hardware": {"cpu": open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": "), "threads": 2},
     "versions": {"python": sys.version.split()[0]}}

def feat(u):
    p = pg.parse_url(u); t = pg.typo_analysis(p); pg.feature_vector(pg.url_features(p, t))
R["feature_extraction"] = bench(feat, urls, warm_list=warm_urls)
rows = [Xs[i:i + 1] for i in range(len(Xs))]
R["inference_catboost_b1"] = bench(lambda x: cat.predict_proba(x), rows)
R["inference_vote_b1"] = bench(lambda x: (cat.predict_proba(x), xg.predict_proba(x)), rows)
R["shap_catboost_b1"] = bench(lambda x: cat.get_feature_importance(Pool(x), type="ShapValues"), rows[:600], warm=100)
R["shap_vote_b1"] = bench(lambda x: (cat.get_feature_importance(Pool(x), type="ShapValues"), xg.get_booster().predict(xgb_lib.DMatrix(x), pred_contribs=True)), rows[:600], warm=100)
for b in (32, 1024):
    batches = [Xs[(i * b) % (len(Xs) - b):(i * b) % (len(Xs) - b) + b] for i in range(300)]
    s = bench(lambda x: cat.predict_proba(x), batches, warm=30)
    R[f"inference_catboost_b{b}_per_url"] = {k: (v / b if k in ("median", "p95", "mean", "sd") else v) for k, v in s.items()}
with tempfile.TemporaryDirectory() as d:
    cat.save_model(f"{d}/m.cbm"); xg.save_model(f"{d}/m.json")
    R["model_size_kb"] = {"catboost": os.path.getsize(f"{d}/m.cbm") / 1024, "xgboost": os.path.getsize(f"{d}/m.json") / 1024}
# full quick verdict through the service code (offline, explained)
pg.STORE.load()
pg._label_scan.cache_clear()
R["assess_url_offline_explained"] = bench(lambda u: pg.assess_url(u, live=False, explain=True), urls_all[2000:3200], warm_list=warm_urls)
# peak memory of a fresh service process
code = ("import resource,sys;sys.path.insert(0,%r);import phishguard as pg;pg.STORE.load();us=%r\n"
        "[pg.assess_url(u,live=False,explain=True) for u in us];print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)") % (str(ROOT), urls[:1000])
R["peak_rss_mb_service"] = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip().split()[-1]) / 1024
# HTTP API and Chrome extension
port = 8765
srv = subprocess.Popen([sys.executable, str(ROOT / "phishguard.py"), "--no-browser", "--port", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=str(ROOT))
try:
    import requests
    for _ in range(60):
        try:
            requests.get(f"http://127.0.0.1:{port}/", timeout=1); break
        except Exception:
            time.sleep(1)
    sess = requests.Session()
    R["http_api_quick"] = bench(lambda u: sess.post(f"http://127.0.0.1:{port}/api/analyze/url", json={"url": u, "live": False}, timeout=10).json(), urls[:600], warm=100, warm_list=warm_urls[:100])
    try:
        from playwright.sync_api import sync_playwright
        ext_dir = tempfile.mkdtemp()
        import shutil
        shutil.copytree(ROOT / "extension", ext_dir, dirs_exist_ok=True)
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(tempfile.mkdtemp(), headless=False, args=[f"--disable-extensions-except={ext_dir}", f"--load-extension={ext_dir}", "--headless=new"])
            ctx.new_page().goto("about:blank")
            sw = ctx.service_workers[0] if ctx.service_workers else ctx.wait_for_event("serviceworker", timeout=15000)
            sw.evaluate(f"chrome.storage.sync.set({{server: 'http://127.0.0.1:{port}', auto: false}})")
            time.sleep(1)
            js = """async (urls) => { const out = []; for (let i = 0; i < urls.length; i++) { const t = performance.now();
                     const r = await analyze(urls[i], false); badge(1, r); out.push(performance.now() - t); } return out; }"""
            ms = sw.evaluate(js, warm_urls[100:200] + urls[600:1200])        # 100 warm-up URLs, then 600 URLs never sent before
            R["extension_quick_verdict"] = stats_ms([m * 1e6 for m in ms[100:]])
            ctx.close()
    except Exception as e:
        R["extension_quick_verdict"] = {"error": repr(e)[:300]}
finally:
    srv.terminate()
save(R, OUT); print(json.dumps(R, indent=1))
