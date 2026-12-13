#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PhishGuard - Multi-modal phishing detection with CatBoost + XGBoost + Explainable AI
====================================================================================

ONE FILE. Everything is inside it: data download, feature extraction, model training,
evaluation, explainable AI, live DNS / TLS / page checks, typo-squatting detection,
e-mail analysis, risk scoring, web dashboard, REST API and the Chrome extension.

HOW TO RUN (Windows / macOS / Linux, Python 3.9 or newer)
---------------------------------------------------------
    python phishguard.py

The first run automatically:
    1. installs the Python libraries it needs (pip),
    2. downloads public phishing + legitimate-site lists and trains CatBoost and XGBoost
       (about 3-8 minutes, done only once; falls back to a synthetic demo set if offline),
    3. writes the Chrome extension to  phishguard_data/chrome_extension/,
    4. opens the dashboard at http://127.0.0.1:8000

Install the Chrome extension:  chrome://extensions  ->  Developer mode  ->  Load unpacked
-> choose the folder  phishguard_data/chrome_extension  (keep PhishGuard running).

OTHER COMMANDS
    python phishguard.py train [--per-class 15000] [--offline] [--phish-file F] [--legit-file F]
    python phishguard.py serve [--port 8000]
    python phishguard.py check https://example.com [--live]
    python phishguard.py email message.eml [--live]
    python phishguard.py extension

Files given with --phish-file / --legit-file are plain text, one full URL per line.
Using your own larger or newer data is the recommended route for the final paper.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import warnings
import zipfile
import zlib
import datetime as dt
import ipaddress
from collections import Counter
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

APP_NAME = "PhishGuard"
VERSION = "1.0"
BASE = Path(__file__).resolve().parent / "phishguard_data"
DEFAULT_PORT = 8000

# --------------------------------------------------------------------------------------
# 0. Dependencies (installed automatically on first run)
# --------------------------------------------------------------------------------------
REQUIRED = [
    ("numpy", "numpy"), ("pandas", "pandas"), ("sklearn", "scikit-learn"),
    ("catboost", "catboost"), ("xgboost", "xgboost"), ("flask", "flask"),
    ("requests", "requests"), ("tldextract", "tldextract"),
    ("dns", "dnspython"), ("rapidfuzz", "rapidfuzz"),
]


def ensure_dependencies() -> None:
    import importlib.util
    missing = [pip for mod, pip in REQUIRED if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print(f"[setup] Installing missing libraries: {', '.join(missing)}")
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", *missing]
    try:
        subprocess.check_call(cmd)
    except Exception:
        print("\n[setup] Automatic installation failed. Please run this once, then start again:\n"
              f"        {sys.executable} -m pip install " + " ".join(missing))
        print("        (If pip reports an 'externally-managed environment', create a virtual "
              "environment first:  python -m venv venv  and activate it.)")
        sys.exit(1)


ensure_dependencies()

import numpy as np                      # noqa: E402
import pandas as pd                     # noqa: E402
import requests                         # noqa: E402
import tldextract                       # noqa: E402
from rapidfuzz.distance import OSA as Levenshtein  # noqa: E402  (edit distance where swapping two adjacent letters costs 1)

warnings.filterwarnings("ignore")
try:
    requests.packages.urllib3.disable_warnings()  # page fetches intentionally skip TLS verification
except Exception:
    pass

# --------------------------------------------------------------------------------------
# 1. Knowledge: protected brands, keywords, abused TLDs, hosting platforms
# --------------------------------------------------------------------------------------
# (brand label, [legitimate registered domains]) - extend this list for your own targets.
BRANDS = [
    ("google", ["google.com", "google.co.in", "gmail.com", "googleapis.com"]),
    ("gmail", ["gmail.com"]), ("youtube", ["youtube.com"]), ("microsoft", ["microsoft.com"]),
    ("outlook", ["outlook.com", "outlook.live.com"]), ("office365", ["office.com"]), ("onedrive", ["onedrive.com"]),
    ("apple", ["apple.com"]), ("icloud", ["icloud.com"]), ("amazon", ["amazon.com", "amazon.in"]),
    ("facebook", ["facebook.com"]), ("instagram", ["instagram.com"]), ("whatsapp", ["whatsapp.com"]),
    ("twitter", ["twitter.com", "x.com"]), ("linkedin", ["linkedin.com"]), ("netflix", ["netflix.com"]),
    ("spotify", ["spotify.com"]), ("paypal", ["paypal.com"]), ("ebay", ["ebay.com"]),
    ("github", ["github.com"]), ("gitlab", ["gitlab.com"]), ("dropbox", ["dropbox.com"]),
    ("docusign", ["docusign.com", "docusign.net"]), ("adobe", ["adobe.com"]), ("zoom", ["zoom.us"]),
    ("telegram", ["telegram.org"]), ("coinbase", ["coinbase.com"]), ("binance", ["binance.com"]),
    ("metamask", ["metamask.io"]), ("blockchain", ["blockchain.com"]), ("steampowered", ["steampowered.com"]),
    ("roblox", ["roblox.com"]), ("chase", ["chase.com"]), ("wellsfargo", ["wellsfargo.com"]),
    ("bankofamerica", ["bankofamerica.com"]), ("citibank", ["citibank.com", "citi.com"]),
    ("americanexpress", ["americanexpress.com"]), ("hsbc", ["hsbc.com", "hsbc.co.in"]),
    ("barclays", ["barclays.co.uk"]), ("sbi", ["sbi.co.in", "onlinesbi.sbi", "onlinesbi.com"]),
    ("statebankofindia", ["sbi.co.in"]), ("hdfcbank", ["hdfcbank.com"]), ("icicibank", ["icicibank.com"]),
    ("axisbank", ["axisbank.com"]), ("kotak", ["kotak.com"]), ("pnbindia", ["pnbindia.in"]),
    ("canarabank", ["canarabank.com"]), ("bankofbaroda", ["bankofbaroda.in"]), ("indusind", ["indusind.com"]),
    ("paytm", ["paytm.com"]), ("phonepe", ["phonepe.com"]), ("razorpay", ["razorpay.com"]),
    ("flipkart", ["flipkart.com"]), ("myntra", ["myntra.com"]), ("swiggy", ["swiggy.com"]),
    ("zomato", ["zomato.com"]), ("irctc", ["irctc.co.in"]), ("incometax", ["incometax.gov.in"]),
    ("uidai", ["uidai.gov.in"]), ("digilocker", ["digilocker.gov.in"]), ("epfindia", ["epfindia.gov.in"]),
    ("indiapost", ["indiapost.gov.in"]), ("jio", ["jio.com"]), ("airtel", ["airtel.in"]),
    ("dhl", ["dhl.com"]), ("fedex", ["fedex.com"]), ("usps", ["usps.com"]), ("ups", ["ups.com"]),
    ("bluedart", ["bluedart.com"]), ("walmart", ["walmart.com"]), ("alibaba", ["alibaba.com"]),
    ("aliexpress", ["aliexpress.com"]), ("mcafee", ["mcafee.com"]), ("norton", ["norton.com"]),
    ("kaspersky", ["kaspersky.com"]), ("anydesk", ["anydesk.com"]), ("teamviewer", ["teamviewer.com"]),
    ("godaddy", ["godaddy.com"]), ("cloudflare", ["cloudflare.com"]), ("wordpress", ["wordpress.com", "wordpress.org"]),
    ("anthropic", ["anthropic.com", "claude.ai"]), ("openai", ["openai.com", "chatgpt.com"]),
]
# The manuscript's experiments used one further label, the authors' institution, added for local testing (it occurs in 7 of
# the 1.6 million URLs used). PHISHGUARD_EXPERIMENT_BRANDS=1 restores it so that reproduce.sh rebuilds the published tables exactly.
if os.environ.get("PHISHGUARD_EXPERIMENT_BRANDS") == "1":
    BRANDS = [("karunya", ["karunya.edu"])] + BRANDS          # at its original position
BRAND_DOMAINS = {d for _, ds in BRANDS for d in ds}

SUSPICIOUS_KEYWORDS = [
    "login", "signin", "sign-in", "logon", "verify", "verification", "secure", "security", "account",
    "update", "confirm", "password", "passwd", "credential", "banking", "wallet", "billing", "payment",
    "invoice", "suspend", "suspended", "unlock", "recover", "recovery", "support", "helpdesk", "authenticate",
    "validate", "otp", "kyc", "refund", "reward", "prize", "webscr", "limited", "alert", "unusual",
]
ABUSED_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "click", "work", "support", "zip", "mov", "icu", "buzz",
    "rest", "fit", "cyou", "cfd", "sbs", "monster", "link", "live", "online", "site", "website", "shop",
    "club", "vip", "loan", "men", "date", "download", "country", "kim", "science", "stream", "racing",
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
    "shorturl.at", "tiny.cc", "rb.gy", "t.ly", "s.id", "bl.ink", "lnkd.in", "adf.ly", "v.gd",
}
HOSTING_PLATFORMS = {
    "000webhostapp.com", "blogspot.com", "weebly.com", "wixsite.com", "wix.com", "github.io", "gitlab.io",
    "netlify.app", "vercel.app", "herokuapp.com", "pages.dev", "workers.dev", "web.app", "firebaseapp.com",
    "glitch.me", "repl.co", "replit.app", "godaddysites.com", "square.site", "webflow.io", "myshopify.com",
    "sites.google.com", "forms.gle", "ipfs.io", "dweb.link", "azurewebsites.net", "cloudfront.net",
    "r2.dev", "surge.sh", "onrender.com", "infinityfreeapp.com", "rf.gd", "epizy.com", "byethost.com",
}
URGENCY_WORDS = [
    "urgent", "immediately", "within 24 hours", "within 48 hours", "act now", "action required",
    "final notice", "last warning", "account will be", "will be suspended", "will be closed",
    "will be blocked", "expires today", "verify now", "confirm now", "limited time", "right away",
    "unauthorized", "unusual activity", "suspicious activity", "failure to", "avoid suspension",
]
CREDENTIAL_WORDS = [
    "password", "passcode", "otp", "one-time", "pin number", "cvv", "card number", "debit card",
    "credit card", "net banking", "netbanking", "login details", "verify your account", "confirm your identity",
    "social security", "aadhaar", "aadhar", "pan card", "bank account", "kyc", "update your details",
]
RISKY_EXTENSIONS = {
    ".exe", ".scr", ".bat", ".cmd", ".com", ".pif", ".js", ".jse", ".vbs", ".wsf", ".ps1", ".jar", ".msi",
    ".iso", ".img", ".lnk", ".hta", ".apk", ".html", ".htm", ".svg", ".zip", ".rar", ".7z", ".docm", ".xlsm",
}
# Look-alike characters (Cyrillic / Greek / misc) -> ASCII
HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "ԛ": "q", "ԝ": "w", "ν": "v", "ο": "o", "ρ": "p", "τ": "t",
    "α": "a", "ε": "e", "ι": "i", "κ": "k", "μ": "u", "η": "n", "β": "b", "ɑ": "a", "ǝ": "e", "ı": "i",
    "ⅼ": "l", "０": "0", "１": "1", "ℓ": "l", "ᴏ": "o", "ꓲ": "l",
}
LEET = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "8": "b", "$": "s", "@": "a", "!": "i"})

_tld = tldextract.TLDExtract(suffix_list_urls=())   # bundled public-suffix snapshot, works offline


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum((v / n) * math.log2(v / n) for v in c.values())

# --------------------------------------------------------------------------------------
# 2. URL parsing, typo-squatting analysis and lexical features
# --------------------------------------------------------------------------------------
_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


def normalize_url(raw: str) -> str:
    u = (raw or "").strip().strip("\"'<>").strip()
    if not u:
        raise ValueError("Please enter a URL.")
    if len(u) > 4096:
        raise ValueError("URL is too long.")
    u = re.sub(r"\s+", "", u)
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", u):
        u = "https://" + u.lstrip("/")
    return u


def parse_url(raw: str) -> dict:
    url = normalize_url(raw)
    try:
        p = urlparse(url)
        host = (p.hostname or "").lower().rstrip(".")
        try:
            port = p.port
        except ValueError:
            port = None
    except ValueError as e:
        raise ValueError(f"Not a valid URL ({e}).")
    if not host:
        raise ValueError("The address has no website name.")
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except Exception:
        ascii_host = host
    is_ip = bool(_IPV4.match(ascii_host)) or ":" in ascii_host
    if is_ip:
        label, sub, suffix, registered = ascii_host, "", "", ascii_host
    else:
        ext = _tld(ascii_host)
        label, sub, suffix = ext.domain, ext.subdomain, ext.suffix
        registered = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
    try:
        label_uni = label.encode("ascii").decode("idna") if label.startswith("xn--") else label
    except Exception:
        label_uni = label
    return {
        "url": url, "scheme": p.scheme.lower(), "host": ascii_host, "host_unicode": host, "port": port,
        "sub": sub, "label": label, "label_uni": label_uni, "suffix": suffix, "registered": registered,
        "path": p.path or "", "query": p.query or "", "is_ip": is_ip,
    }


def skeleton(label: str) -> str:
    s = unicodedata.normalize("NFKC", label.lower())
    s = "".join(HOMOGLYPHS.get(ch, ch) for ch in s)
    s = s.translate(LEET).replace("rn", "m").replace("vv", "w").replace("-", "").replace("_", "")
    return s


@lru_cache(maxsize=300000)
def _label_scan(label: str):
    """Compare one domain label against every protected brand. Cached - labels repeat a lot."""
    skel = skeleton(label)
    tokens = set(t for t in re.split(r"[-_.]", label) if t)
    min_dist, max_sim = 9, 0.0
    close = homog = contain = same = None      # (rank, brand index, distance)
    for i, (bl, _) in enumerate(BRANDS):
        L = len(bl)
        if label == bl:
            same = same or i
            continue
        if skel == bl or (L >= 5 and skel != label and bl in skel and bl not in label):
            homog = homog if homog is not None else i      # look-alike / leet spelling of the brand
            continue
        if L >= 4:
            d = Levenshtein.distance(label, bl)
            sim = 1 - d / max(len(label), L)
            if d < min_dist:
                min_dist = d
            if sim > max_sim:
                max_sim = sim
            maxd = 1 if L < 8 else 2
            if L >= 5 and d <= maxd and close is None:
                close = (i, d)
            elif L >= 5 and d <= maxd and close is not None and d < close[1]:
                close = (i, d)
        if (L >= 5 and bl in label) or bl in tokens:
            contain = contain if contain is not None else i
    if len(tokens) > 1 and contain is None:           # e.g. "kaarunya-login": a misspelt brand inside a hyphenated name
        for tok in tokens:
            if len(tok) >= 5 and tok != label:
                _, _, c2, h2, _, _ = _label_scan(tok)
                hit = h2 if h2 is not None else (c2[0] if c2 is not None else None)
                if hit is not None:
                    contain = hit
                    break
    return min_dist, max_sim, close, homog, contain, same


def typo_analysis(p: dict) -> dict:
    """Typo-squatting / brand-impersonation signals for one parsed URL."""
    res = {
        "is_brand": 0, "min_dist": 6, "max_sim": 0.0, "brand_in_label": 0, "brand_in_sub": 0,
        "brand_in_path": 0, "homoglyph": 0, "same_label_other_tld": 0, "close_typo": 0,
        "best_brand": None, "intended": None, "kind": None,
    }
    if p["is_ip"] or not p["label"]:
        return res
    if p["registered"] in BRAND_DOMAINS:
        res["is_brand"] = 1
        return res
    label = p["label_uni"].lower()
    min_dist, max_sim, close, homog, contain, same = _label_scan(label)
    res["min_dist"] = min(min_dist, 6)
    res["max_sim"] = round(max_sim, 3)
    sub = p["sub"].lower()
    path = (p["path"] + "?" + p["query"]).lower()
    stoks = set(t for t in re.split(r"[.\-_]", sub) if t)
    in_sub = in_path = None
    for i, (bl, _) in enumerate(BRANDS):
        if in_sub is None and sub and ((len(bl) >= 5 and bl in sub) or bl in stoks):
            in_sub = i
        if in_path is None and len(bl) >= 5 and bl in path:
            in_path = i
    cand = []   # (priority, brand index, kind)
    if homog is not None:
        res["homoglyph"] = 1
        cand.append((0, homog, "homoglyph"))
    if close is not None:
        res["close_typo"] = 1
        cand.append((1 + close[1] / 10, close[0], "typo"))
    if in_sub is not None:
        res["brand_in_sub"] = 1
        cand.append((2, in_sub, "brand_in_subdomain"))
    if contain is not None:
        res["brand_in_label"] = 1
        cand.append((3, contain, "brand_in_domain"))
    if same is not None:
        res["same_label_other_tld"] = 1
        cand.append((4, same, "same_name_other_ending"))
    if in_path is not None:
        res["brand_in_path"] = 1
        cand.append((5, in_path, "brand_in_path"))
    if cand:
        cand.sort()
        _, idx, kind = cand[0]
        res["best_brand"] = BRANDS[idx][0]
        res["intended"] = BRANDS[idx][1][0]
        res["kind"] = kind
    return res


FEATURES = [
    "url_len", "host_len", "path_len", "query_len", "n_dots_host", "n_hyphens_host", "n_digits_host",
    "n_digits_url", "n_subdomains", "n_at", "n_slashes", "n_qmarks", "n_equals", "n_amps", "n_percent",
    "n_underscores", "has_ip", "has_port", "double_slash_path", "punycode", "tld_abused", "tld_len",
    "shortener", "hosting_platform", "host_entropy", "path_entropy", "digit_ratio", "special_ratio",
    "kw_host", "kw_path", "longest_host_token", "avg_host_token", "n_path_segments", "path_script_ext",
    "path_risky_ext", "typo_is_brand", "typo_min_dist", "typo_max_sim", "brand_in_label", "brand_in_sub",
    "brand_in_path", "homoglyph_hit", "same_label_other_tld",
]
TYPO_FEATURES = [f for f in FEATURES if f.startswith("typo_") or f in
                 ("brand_in_label", "brand_in_sub", "brand_in_path", "homoglyph_hit", "same_label_other_tld")]


def url_features(p: dict, typo: dict | None = None) -> dict:
    """Static (offline) features. HTTPS is deliberately NOT a feature: it is not proof of safety."""
    typo = typo if typo is not None else typo_analysis(p)
    url, host, path, query = p["url"], p["host"], p["path"], p["query"]
    full_lower = (host + path + "?" + query).lower()
    host_tokens = [t for t in re.split(r"[.\-]", host) if t]
    sub_parts = [s for s in p["sub"].split(".") if s and s != "www"]
    registered = p["registered"]
    last_tld = p["suffix"].split(".")[-1] if p["suffix"] else ""
    path_l = path.lower()
    ext_m = re.search(r"\.([a-z0-9]{1,5})$", path_l)
    ext = ("." + ext_m.group(1)) if ext_m else ""
    n = max(len(url), 1)
    f = {
        "url_len": len(url), "host_len": len(host), "path_len": len(path), "query_len": len(query),
        "n_dots_host": host.count("."), "n_hyphens_host": host.count("-"),
        "n_digits_host": sum(c.isdigit() for c in host), "n_digits_url": sum(c.isdigit() for c in url),
        "n_subdomains": len(sub_parts), "n_at": url.count("@"), "n_slashes": url.count("/"),
        "n_qmarks": url.count("?"), "n_equals": url.count("="), "n_amps": url.count("&"),
        "n_percent": url.count("%"), "n_underscores": url.count("_"),
        "has_ip": int(p["is_ip"]), "has_port": int(p["port"] not in (None, 80, 443)),
        "double_slash_path": int("//" in path), "punycode": int("xn--" in host),
        "tld_abused": int(last_tld in ABUSED_TLDS), "tld_len": len(last_tld),
        "shortener": int(registered in SHORTENERS),
        "hosting_platform": int(any(host == h or host.endswith("." + h) for h in HOSTING_PLATFORMS)),
        "host_entropy": round(shannon_entropy(host), 4), "path_entropy": round(shannon_entropy(path + query), 4),
        "digit_ratio": round(sum(c.isdigit() for c in url) / n, 4),
        "special_ratio": round(sum(not c.isalnum() for c in url) / n, 4),
        "kw_host": sum(k in host for k in SUSPICIOUS_KEYWORDS),
        "kw_path": sum(k in (path_l + "?" + query.lower()) for k in SUSPICIOUS_KEYWORDS),
        "longest_host_token": max((len(t) for t in host_tokens), default=0),
        "avg_host_token": round(sum(len(t) for t in host_tokens) / max(len(host_tokens), 1), 3),
        "n_path_segments": len([s for s in path.split("/") if s]),
        "path_script_ext": int(ext in (".php", ".asp", ".aspx", ".jsp", ".cgi")),
        "path_risky_ext": int(ext in RISKY_EXTENSIONS and ext not in (".html", ".htm")),
        "typo_is_brand": typo["is_brand"], "typo_min_dist": typo["min_dist"], "typo_max_sim": typo["max_sim"],
        "brand_in_label": typo["brand_in_label"], "brand_in_sub": typo["brand_in_sub"],
        "brand_in_path": typo["brand_in_path"], "homoglyph_hit": typo["homoglyph"],
        "same_label_other_tld": typo["same_label_other_tld"],
    }
    del full_lower
    return f


def feature_vector(f: dict) -> list:
    return [float(f[k]) for k in FEATURES]

# --------------------------------------------------------------------------------------
# 3. Training data (public lists, your own files, or an offline synthetic demo set)
# --------------------------------------------------------------------------------------
CACHE = BASE / "cache"
PHISH_URL = "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt"
TRANCO_URL = "https://tranco-list.eu/top-1m.csv.zip"
OPENDNS_URL = "https://raw.githubusercontent.com/opendns/public-domain-lists/master/opendns-top-domains.txt"
UA = {"User-Agent": "Mozilla/5.0 (PhishGuard research tool)"}


def download(url: str, dest: Path, max_age_days: float = 7, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (time.time() - dest.stat().st_mtime) < max_age_days * 86400 and dest.stat().st_size > 0:
        return dest
    print(f"[data] downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers=UA) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done, last = 0, 0
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total and done - last > 8 << 20:
                    print(f"       {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="\r")
                    last = done
    tmp.replace(dest)
    print("       done.                      ")
    return dest


def _read_lines(path: Path) -> list:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")]


WORDS = ("garden river stone maple cloud pixel orbit lunar harbor summit forest meadow copper silver "
         "bright swift noble quiet rapid solid urban rural coastal alpine delta echo falcon glacier "
         "horizon island jungle kernel lantern marble nectar ocean prairie quartz raven saffron tundra "
         "umbra velvet willow yonder zephyr atlas beacon cobalt dynamo ember fabric gadget hybrid "
         "ignite jigsaw keystone legacy matrix nimbus object pioneer quantum relay signal timber "
         "unity vector widget xenon yield zenith bakery clinic studio academy travel health music "
         "photo sports news books games foods movies realty motors energy labs works tech media").split()
SYN_TLDS = ["com"] * 10 + ["org"] * 2 + ["net"] * 2 + ["in"] * 4 + ["co.in"] * 2 + ["ac.in", "edu.in", "org.in", "gov.in", "io", "edu", "co.uk", "info", "app", "dev"]
PATH_WORDS = ["about", "products", "contact", "news", "blog", "help", "pricing", "careers", "store", "support",
              "login", "account", "settings", "search", "docs", "category", "item", "article", "profile", "cart"]


def synth_legit_domain(rng: random.Random) -> str:
    a, b = rng.choice(WORDS), rng.choice(WORDS)
    style = rng.random()
    if style < 0.06:
        return f"{a}.{rng.choice(['tn', 'kl', 'ka', 'mh', 'up', 'ap', 'gj', 'wb'])}.nic.in"
    name = a + b if style < 0.5 else (f"{a}-{b}" if style < 0.7 else (a + str(rng.randint(1, 99)) if style < 0.8 else a))
    return f"{name}.{rng.choice(SYN_TLDS)}"


def synth_path(rng: random.Random) -> str:
    """A realistic path/query for ordinary websites (articles, products, videos, docs, tracking parameters)."""
    hexs = lambda a, b: "".join(rng.choice("abcdef0123456789") for _ in range(rng.randint(a, b)))
    alnum = lambda a, b: "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") for _ in range(rng.randint(a, b)))
    slug = lambda a, b: "-".join(rng.choice(WORDS) for _ in range(rng.randint(a, b)))
    r = rng.random()
    if r < 0.08:
        return "/" + rng.choice(["index.html", "home", "en", "about", "products", "login", "index.php"])
    if r < 0.28:
        return "/" + "/".join(rng.choice(PATH_WORDS) for _ in range(rng.randint(1, 3))) + rng.choice(["", ".html", ".php", ".aspx"])
    if r < 0.42:
        return f"/{rng.choice(PATH_WORDS)}/{slug(3, 14)}" + rng.choice(["", ".html", ".ece", ".cms", ".htm"])
    if r < 0.52:
        return f"/{rng.randint(2015, 2026)}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{slug(3, 12)}/"
    if r < 0.60:
        return f"/{rng.choice(['questions', 'issues', 'posts', 'threads', 'article', 'item'])}/{rng.randint(1000, 99999999)}/{slug(2, 12)}"
    if r < 0.68:
        return f"/watch?v={alnum(11, 11)}" + rng.choice(["", f"&t={rng.randint(1, 900)}s", "&list=" + alnum(18, 34)])
    if r < 0.75:
        return f"/{rng.choice(['dp', 'gp/product', 'p', 'itm'])}/{alnum(10, 10).upper()}?ref={slug(1, 3)}&keywords={slug(1, 3)}&qid={rng.randint(10**9, 10**10)}"
    if r < 0.82:
        return f"/wiki/{'_'.join(w.capitalize() for w in (rng.choice(WORDS) for _ in range(rng.randint(1, 4))))}"
    if r < 0.88:
        return f"/@{rng.choice(WORDS)}/{slug(3, 9)}-{hexs(8, 12)}"
    path = "/" + rng.choice(PATH_WORDS) + "/" + hexs(8, 32)
    return path + rng.choice(["", f"?id={rng.randint(1, 99999)}", f"?utm_source={rng.choice(WORDS)}&utm_medium=email&ref={rng.randint(1, 999)}",
                              f"?q={rng.choice(WORDS)}+{rng.choice(WORDS)}&page={rng.randint(1, 9)}", f"#{rng.choice(WORDS)}",
                              f"?session={hexs(16, 32)}&lang=en"])


def legit_url_from_domain(domain: str, rng: random.Random, pool: list | None = None) -> str:
    """URL variants for a domain-only list. Paths come from a pool shared with the phishing class, so the
    path alone can not reveal the label (the model is pushed to learn the HOST, which is what a
    domain-only legitimate list can really teach it)."""
    scheme = "https" if rng.random() < 0.85 else "http"
    host = domain
    r = rng.random()
    if r < 0.40:
        host = "www." + domain
    elif r < 0.55:
        host = rng.choice(["mail", "accounts", "login", "support", "docs", "m", "en", "shop", "blog", "help"]) + "." + domain
    if rng.random() < 0.20:
        path = "/" if rng.random() < 0.5 else ""
    elif pool and rng.random() < 0.30:
        path = rng.choice(pool)
    else:
        path = synth_path(rng)
    return f"{scheme}://{host}{path}"


def _mutate(label: str, rng: random.Random) -> str:
    if len(label) < 4:
        return label + "-"
    i = rng.randrange(1, len(label) - 1)
    k = rng.random()
    if k < 0.25:
        return label[:i] + label[i] + label[i:]                      # duplicate letter
    if k < 0.45:
        return label[:i] + label[i + 1:]                              # drop letter
    if k < 0.65:
        return label[:i] + label[i + 1] + label[i] + label[i + 2:] if i + 2 <= len(label) else label  # swap
    if k < 0.85:
        sub = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5"}
        for j, ch in enumerate(label):
            if ch in sub:
                return label[:j] + sub[ch] + label[j + 1:]
        return label + "s"
    return label[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + label[i + 1:]


def synth_phish_url(rng: random.Random) -> str:
    brand = rng.choice(BRANDS)[0]
    kw = rng.choice(["login", "verify", "secure", "account", "update", "signin", "confirm", "support", "banking", "wallet"])
    rnd = lambda a, b: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(rng.randint(a, b)))
    bad_tld = rng.choice(sorted(ABUSED_TLDS) + ["com", "net", "info", "ru", "cn"])
    path = rng.choice([f"/{kw}", f"/{kw}.php", f"/{brand}/{kw}/index.php", f"/wp-content/{rnd(4, 8)}/{kw}.html",
                       f"/{rnd(6, 12)}/{kw}?id={rnd(8, 20)}", f"/{kw}/{brand}.php?session={rnd(16, 32)}", ""])
    k = rng.random()
    scheme = "https" if rng.random() < 0.6 else "http"
    if k < 0.25:
        host = f"{_mutate(brand, rng)}.{rng.choice(['com', 'net', 'org', 'in', bad_tld])}"
    elif k < 0.45:
        host = rng.choice([f"{brand}-{kw}", f"{kw}-{brand}", f"{brand}{kw}", f"{brand}-{rnd(2, 5)}"]) + "." + rng.choice(["com", "net", bad_tld, "info"])
    elif k < 0.60:
        host = rng.choice([f"{brand}.com.{rnd(5, 10)}.{bad_tld}", f"{kw}.{brand}.{rnd(5, 9)}.{bad_tld}", f"{brand}.{kw}.{rnd(5, 9)}-{rnd(2, 4)}.com"])
    elif k < 0.70:
        host = ".".join(str(rng.randint(1, 254)) for _ in range(4))
        scheme = "http"
        path = path or f"/{brand}/{kw}.php"
    elif k < 0.85:
        host = f"{rnd(8, 16)}.{bad_tld}"
    else:
        host = f"{brand}-{kw}-{rnd(2, 5)}." + rng.choice(["000webhostapp.com", "weebly.com", "blogspot.com", "github.io", "netlify.app", "web.app", "pages.dev"])
    return f"{scheme}://{host}{path}"


def build_dataset(per_class: int = 15000, offline: bool = False, phish_file: str | None = None,
                  legit_file: str | None = None, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    phish_urls, legit_urls, source = [], [], []

    # ---- phishing -------------------------------------------------------------
    if phish_file:
        lines = [l for l in _read_lines(Path(phish_file))]
        source.append(f"phishing: {phish_file}")
    elif not offline:
        try:
            lines = _read_lines(download(PHISH_URL, CACHE / "phishing-links-ACTIVE.txt"))
            source.append("phishing: Phishing.Database (mitchellkrogza, GitHub)")
        except Exception as e:
            print(f"[data] could not download phishing list ({e.__class__.__name__}). Using synthetic demo data.")
            lines, offline = [], True
    else:
        lines = []
    pool: list = []
    if lines:
        lines = [l for l in lines if l.lower().startswith(("http://", "https://")) and len(l) <= 2000]
        rng.shuffle(lines)
        per_domain = Counter()
        picked = []
        for l in lines:
            try:
                p = parse_url(l)
            except ValueError:
                continue
            if per_domain[p["registered"]] >= 12:
                continue
            per_domain[p["registered"]] += 1
            pq = p["path"] + (("?" + p["query"]) if p["query"] else "")
            if pq not in ("", "/") and len(pq) <= 300:
                pool.append(pq)
            picked.append((l, p["scheme"], urlparse(p["url"]).netloc))
            if len(picked) >= per_class:
                break
        # Path augmentation: a host is seen with its own path, with no path, or with a path taken from the shared pool.
        for l, scheme, netloc in picked:
            r = rng.random()
            if r < 0.15 or not pool:
                u = f"{scheme}://{netloc}" + ("/" if rng.random() < 0.5 else "")
            elif r < 0.45:
                u = l
            else:
                u = f"{scheme}://{netloc}" + (rng.choice(pool) if rng.random() < 0.5 else synth_path(rng))
            phish_urls.append(u)
    if not phish_urls:
        offline = True
        phish_urls = [synth_phish_url(rng) for _ in range(per_class)]
        source.append("phishing: SYNTHETIC")

    # ---- legitimate -----------------------------------------------------------
    domains, full_urls = [], []
    if legit_file:
        full_urls = [l if "://" in l else "https://" + l for l in _read_lines(Path(legit_file))]
        source.append(f"legitimate: {legit_file}")
    elif not offline:
        try:
            z = zipfile.ZipFile(io.BytesIO(download(TRANCO_URL, CACHE / "tranco.zip").read_bytes()))
            name = z.namelist()[0]
            rows = [r for r in csv.reader(io.TextIOWrapper(z.open(name), encoding="utf-8")) if len(r) >= 2]
            domains = [r[1].strip().lower() for r in rows[:100000]]
            source.append("legitimate: Tranco top sites")
        except Exception:
            try:
                domains = _read_lines(download(OPENDNS_URL, CACHE / "opendns-top-domains.txt"))
                domains += [synth_legit_domain(rng) for _ in range(int(len(domains) * 0.35))]
                source.append("legitimate: OpenDNS top-10k domains + 35% synthetic long-tail hostnames")
            except Exception as e:
                print(f"[data] could not download legitimate list ({e.__class__.__name__}). Using synthetic demo data.")
    if not domains and not full_urls:
        domains = sorted({d for d in BRAND_DOMAINS}) + [synth_legit_domain(rng) for _ in range(per_class)]
        source.append("legitimate: SYNTHETIC")
    if full_urls:
        rng.shuffle(full_urls)
        legit_urls = full_urls[:per_class]
    else:
        domains = list(dict.fromkeys(d for d in domains if re.fullmatch(r"[a-z0-9.\-]+\.[a-z]{2,}", d)))
        if len(domains) <= per_class * 3:
            rng.shuffle(domains)
            top = domains[: max(per_class, 1)]
        else:
            top = rng.sample(domains[:60000], per_class)
        i = 0
        while len(legit_urls) < per_class and top:
            legit_urls.append(legit_url_from_domain(top[i % len(top)], rng, pool))
            i += 1

    rows = []
    for u in phish_urls:
        rows.append((u, 1))
    for u in legit_urls:
        rows.append((u, 0))
    df = pd.DataFrame(rows, columns=["url", "label"])
    df["data_source"] = " | ".join(source)
    df["synthetic"] = "SYNTHETIC" in df["data_source"].iloc[0]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# 4. Model training and evaluation (CatBoost + XGBoost + soft-vote fusion)
# --------------------------------------------------------------------------------------
def _metrics(y, prob, ms=None, thr=0.5) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, prob)), "fpr": float(fp / max(fp + tn, 1)),
        "fnr": float(fn / max(fn + tp, 1)),
    }
    if ms is not None:
        out["inference_ms_per_url"] = float(ms)
    return out


def _timed_proba(model, X):
    t0 = time.perf_counter()
    p = model.predict_proba(X)[:, 1]
    return p, (time.perf_counter() - t0) / max(len(X), 1) * 1000


def train_models(per_class: int = 15000, offline: bool = False, phish_file: str | None = None,
                 legit_file: str | None = None, seed: int = 42) -> dict:
    from catboost import CatBoostClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupShuffleSplit
    from xgboost import XGBClassifier

    BASE.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print("\n=== PhishGuard training ===")
    df = build_dataset(per_class, offline, phish_file, legit_file, seed)
    synthetic = bool(df["synthetic"].iloc[0])
    if synthetic:
        print("\n[!] SYNTHETIC DEMO DATA is being used (no internet or --offline). The scores below are NOT\n"
              "    scientific results. Re-run with internet access, or pass --phish-file / --legit-file.\n")
    print(f"[data] {len(df)} URLs  ({int(df.label.sum())} phishing / {int((1 - df.label).sum())} legitimate)")
    print("[features] extracting ...")
    X, y, groups, keep = [], [], [], []
    for i, (u, lab) in enumerate(zip(df.url, df.label)):
        try:
            p = parse_url(u)
            X.append(feature_vector(url_features(p)))
            y.append(lab)
            groups.append(p["registered"])
        except Exception:
            continue
        if (i + 1) % 10000 == 0:
            print(f"          {i + 1}/{len(df)}", end="\r")
    X, y, groups = np.array(X, dtype=np.float32), np.array(y), np.array(groups)
    print(f"[features] {X.shape[0]} samples x {X.shape[1]} features                ")

    # Split BY DOMAIN so the same website never appears in both train and test (no leakage).
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=seed)
    tr2, va = next(gss2.split(X[tr_idx], y[tr_idx], groups[tr_idx]))
    tr_i, va_i = tr_idx[tr2], tr_idx[va]
    Xtr, ytr, Xva, yva, Xte, yte = X[tr_i], y[tr_i], X[va_i], y[va_i], X[te_idx], y[te_idx]
    print(f"[split] train {len(Xtr)} / validation {len(Xva)} / test {len(Xte)} (grouped by domain)")

    print("[train] CatBoost ...")
    cat = CatBoostClassifier(iterations=700, depth=6, learning_rate=0.08, loss_function="Logloss",
                             random_seed=seed, verbose=0, thread_count=-1, early_stopping_rounds=60)
    cat.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
    print("[train] XGBoost ...")
    xgb = XGBClassifier(n_estimators=700, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9,
                        tree_method="hist", eval_metric="logloss", early_stopping_rounds=60, n_jobs=-1,
                        random_state=seed)
    xgb.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

    res = {}
    pc, ms_c = _timed_proba(cat, Xte)
    px, ms_x = _timed_proba(xgb, Xte)
    pv = (pc + px) / 2
    res["CatBoost"] = _metrics(yte, pc, ms_c)
    res["XGBoost"] = _metrics(yte, px, ms_x)
    res["CatBoost + XGBoost (soft vote)"] = _metrics(yte, pv, ms_c + ms_x)

    # Deployed model. Over ten seeds the soft vote was not better than CatBoost alone (manuscript, Table 6), so the
    # default is CatBoost, whose TreeSHAP values explain exactly the probability that is shown. XGBoost is still trained
    # as a reference; set PHISHGUARD_STRATEGY=soft_vote (or xgboost) to deploy the alternative.
    strategy = os.environ.get("PHISHGUARD_STRATEGY", "catboost")
    if strategy not in ("catboost", "soft_vote", "xgboost"):
        strategy = "catboost"
    print(f"[model] deployed strategy: {strategy}")

    # Reference baselines (NOT part of the deployed pipeline).
    print("[baseline] Random Forest ...")
    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    p, ms = _timed_proba(rf, Xte)
    res["Random Forest (baseline)"] = _metrics(yte, p, ms)
    try:
        from lightgbm import LGBMClassifier
        print("[baseline] LightGBM ...")
        lgb = LGBMClassifier(n_estimators=400, learning_rate=0.08, random_state=seed, verbose=-1).fit(Xtr, ytr)
        p, ms = _timed_proba(lgb, Xte)
        res["LightGBM (baseline)"] = _metrics(yte, p, ms)
    except Exception:
        pass

    # Ablation: do the typo-squatting / brand features help?  (live DNS features cannot be ablated on
    # an offline URL list - they do not exist for historical URLs - see notes in the dashboard.)
    print("[ablation] lexical-only vs lexical + typo-squatting ...")
    keep_cols = [i for i, f in enumerate(FEATURES) if f not in TYPO_FEATURES]
    xg2 = XGBClassifier(n_estimators=700, max_depth=6, learning_rate=0.08, subsample=0.9, colsample_bytree=0.9,
                        tree_method="hist", eval_metric="logloss", early_stopping_rounds=60, n_jobs=-1,
                        random_state=seed)
    xg2.fit(Xtr[:, keep_cols], ytr, eval_set=[(Xva[:, keep_cols], yva)], verbose=False)
    ablation = {
        "URL lexical features only (XGBoost)": _metrics(yte, xg2.predict_proba(Xte[:, keep_cols])[:, 1]),
        "+ typo-squatting / brand features (XGBoost)": res["XGBoost"],
    }

    # Global explanation: mean |SHAP| averaged over both models on a test sample.
    from catboost import Pool
    import xgboost as xgb_lib
    idx = np.random.RandomState(seed).choice(len(Xte), size=min(2000, len(Xte)), replace=False)
    sc = cat.get_feature_importance(Pool(Xte[idx]), type="ShapValues")[:, :-1]
    sx = xgb.get_booster().predict(xgb_lib.DMatrix(Xte[idx]), pred_contribs=True)[:, :-1]
    imp = (np.abs(sc).mean(0) + np.abs(sx).mean(0)) / 2
    top = sorted(zip(FEATURES, imp.tolist()), key=lambda t: -t[1])[:15]

    cat.save_model(str(BASE / "catboost.cbm"))
    xgb.save_model(str(BASE / "xgboost.json"))
    trusted = sorted({_safe_registered(d) for d in (df.url[df.label == 0].tolist())} | BRAND_DOMAINS)
    trusted = [t for t in trusted if t][:50000]
    (BASE / "trusted_domains.json").write_text(json.dumps(trusted))
    meta = {
        "version": VERSION, "trained_at": utcnow(), "features": FEATURES, "strategy": strategy,
        "data_source": df["data_source"].iloc[0], "synthetic": synthetic, "n_samples": int(len(X)),
        "n_train": int(len(Xtr)), "n_val": int(len(Xva)), "n_test": int(len(Xte)),
        "metrics": res, "ablation": ablation, "top_features": top, "seconds": round(time.time() - t_start, 1),
    }
    (BASE / "meta.json").write_text(json.dumps(meta, indent=2))

    print("\n=== Test-set results (domain-grouped split) ===")
    print(f"{'Model':36s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s} {'AUC':>7s} {'FPR':>7s} {'ms/URL':>8s}")
    for k, m in res.items():
        print(f"{k:36s} {m['accuracy']:7.4f} {m['precision']:7.4f} {m['recall']:7.4f} {m['f1']:7.4f} "
              f"{m['roc_auc']:7.4f} {m['fpr']:7.4f} {m.get('inference_ms_per_url', 0):8.4f}")
    print(f"\nSaved models to {BASE}  (took {meta['seconds']} s)\n")
    return meta


def _safe_registered(url: str) -> str:
    try:
        return parse_url(url)["registered"]
    except Exception:
        return ""

# --------------------------------------------------------------------------------------
# 5. Model store, prediction and explainable AI (SHAP values from CatBoost + XGBoost)
# --------------------------------------------------------------------------------------
class ModelStore:
    def __init__(self):
        self.cat = self.xgb = self.meta = None
        self.trusted: set = set()
        self.lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.cat is not None and self.xgb is not None

    def load(self) -> bool:
        if not (BASE / "catboost.cbm").exists() or not (BASE / "xgboost.json").exists() or not (BASE / "meta.json").exists():
            return False
        from catboost import CatBoostClassifier
        from xgboost import XGBClassifier
        cat = CatBoostClassifier()
        cat.load_model(str(BASE / "catboost.cbm"))
        xgb = XGBClassifier()
        xgb.load_model(str(BASE / "xgboost.json"))
        self.meta = json.loads((BASE / "meta.json").read_text())
        if self.meta.get("features") != FEATURES:
            print("[model] Stored models were trained with a different feature set - please retrain "
                  "(python phishguard.py train).")
            return False
        try:
            self.trusted = set(json.loads((BASE / "trusted_domains.json").read_text()))
        except Exception:
            self.trusted = set()
        self.cat, self.xgb = cat, xgb
        return True


STORE = ModelStore()


def ml_predict(vectors: list, explain: bool = False) -> dict:
    """Returns CatBoost, XGBoost and fused probabilities (+ per-feature SHAP contributions)."""
    if not STORE.ready:
        raise RuntimeError("Models are not trained yet. Run:  python phishguard.py train")
    from catboost import Pool
    import xgboost as xgb_lib
    X = np.array(vectors, dtype=np.float32)
    strategy = STORE.meta.get("strategy", "catboost")
    with STORE.lock:
        pc = STORE.cat.predict_proba(X)[:, 1]
        px = STORE.xgb.predict_proba(X)[:, 1]
        contrib = None
        if explain:   # TreeSHAP only for the learner(s) whose probability is shown
            sc = STORE.cat.get_feature_importance(Pool(X), type="ShapValues") if strategy in ("catboost", "soft_vote") else None
            sx = STORE.xgb.get_booster().predict(xgb_lib.DMatrix(X), pred_contribs=True) if strategy in ("xgboost", "soft_vote") else None
            contrib = {"soft_vote": lambda: (sc + sx) / 2, "catboost": lambda: sc, "xgboost": lambda: sx}[strategy]()[:, :-1]
    fused = {"soft_vote": (pc + px) / 2, "catboost": pc, "xgboost": px}[strategy]
    return {"catboost": pc, "xgboost": px, "fused": fused, "contrib": contrib, "strategy": strategy}


def ml_reason(name: str, f: dict, p: dict):
    last = p["suffix"].split(".")[-1] if p["suffix"] else ""
    minimum = {"n_dots_host": 3, "n_hyphens_host": 2, "n_subdomains": 3, "n_digits_host": 3, "url_len": 75,
               "host_len": 30, "digit_ratio": 0.25, "special_ratio": 0.35, "n_percent": 3}
    if name in minimum and f[name] < minimum[name]:
        return None
    return {
        "has_ip": "The address uses a raw IP number instead of a normal website name.",
        "n_subdomains": f"The address has an unusually long chain of subdomains ({int(f['n_subdomains'])}).",
        "kw_host": "Words like 'login', 'secure' or 'verify' appear in the website name.",
        "kw_path": "Words like 'login', 'verify' or 'account' appear in the page address.",
        "n_hyphens_host": f"The website name contains {int(f['n_hyphens_host'])} hyphens, which is unusual for real brands.",
        "tld_abused": f"The domain ending '.{last}' is frequently used by scam websites.",
        "url_len": f"The address is unusually long ({int(f['url_len'])} characters).",
        "host_len": "The website name is unusually long.",
        "host_entropy": "The website name looks randomly generated.",
        "longest_host_token": "The website name contains a long, random-looking word.",
        "punycode": "The domain uses look-alike international characters.",
        "n_at": "The address contains an '@' symbol, which can hide the real destination.",
        "shortener": "A link-shortening service hides the real destination.",
        "hosting_platform": "The page is hosted on a free hosting / site-builder platform.",
        "n_digits_host": "The website name contains many digits.",
        "digit_ratio": "The address contains an unusual number of digits.",
        "path_risky_ext": "The link points to a downloadable file or archive.",
        "path_script_ext": "The link points to a script page (.php/.asp), common on throw-away phishing kits.",
        "double_slash_path": "The address contains a suspicious double slash in its path.",
        "n_percent": "The address contains many encoded characters.",
        "has_port": "The address uses an unusual network port.",
        "path_entropy": "The page path looks random or machine-generated.",
        "n_dots_host": "The website name has many dots / sections.",
        "special_ratio": "The address contains an unusual number of special characters.",
    }.get(name)


# --------------------------------------------------------------------------------------
# 6. Live intelligence: DNS, TLS certificate, domain age (RDAP), redirects, page content
# --------------------------------------------------------------------------------------
ALLOW_PRIVATE = os.environ.get("PHISHGUARD_ALLOW_PRIVATE") == "1"


def is_public_ip(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return not (a.is_private or a.is_loopback or a.is_link_local or a.is_multicast or a.is_reserved or a.is_unspecified)


def host_is_safe_to_contact(host: str) -> bool:
    """SSRF guard: never let this tool be used to probe your own network."""
    if ALLOW_PRIVATE:
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return False
    ips = {i[4][0] for i in infos}
    return bool(ips) and all(is_public_ip(ip) for ip in ips)


def dns_info(host: str, registered: str, timeout: float = 3.0) -> dict:
    out = {"checked": True, "resolves": False, "nxdomain": False, "a": [], "aaaa": [], "cname": [], "mx": [],
           "ns": [], "ttl": None, "method": "dnspython", "error": None}
    try:
        import dns.exception
        import dns.resolver
        res = dns.resolver.Resolver()
        res.lifetime = res.timeout = timeout
        for rtype, key, name in (("A", "a", host), ("AAAA", "aaaa", host), ("CNAME", "cname", host),
                                 ("MX", "mx", registered), ("NS", "ns", registered)):
            try:
                ans = res.resolve(name, rtype)
                out[key] = sorted({str(r).rstrip(".") for r in ans})[:8]
                if rtype == "A":
                    out["ttl"] = ans.rrset.ttl
            except dns.resolver.NXDOMAIN:
                out["nxdomain"] = True
                break
            except (dns.resolver.NoAnswer, dns.resolver.NoNameservers, dns.exception.Timeout,
                    dns.resolver.YXDOMAIN, dns.name.EmptyLabel if hasattr(dns, "name") else Exception):
                continue
    except Exception as e:                         # no resolver configuration etc. -> plain socket fallback
        out["method"], out["error"] = "socket", e.__class__.__name__
    if not out["a"] and not out["aaaa"] and not out["nxdomain"]:
        try:
            for fam, key in ((socket.AF_INET, "a"), (socket.AF_INET6, "aaaa")):
                try:
                    out[key] = sorted({i[4][0] for i in socket.getaddrinfo(host, None, fam)})[:8]
                except socket.gaierror:
                    pass
        except Exception:
            pass
    out["resolves"] = bool(out["a"] or out["aaaa"])
    if not out["resolves"] and not out["nxdomain"] and out["method"] == "socket":
        out["nxdomain"] = True
    return out


def tls_info(host: str, timeout: float = 4.0) -> dict:
    out = {"checked": True, "reachable": False, "valid": None, "error": None, "issuer": None, "subject": None,
           "age_days": None, "days_left": None}
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((host, 443), timeout=timeout) as s:
            with ctx.wrap_socket(s, server_hostname=host) as ss:
                cert = ss.getpeercert()
        out["reachable"], out["valid"] = True, True
    except ssl.SSLCertVerificationError as e:
        out["reachable"], out["valid"], out["error"] = True, False, getattr(e, "verify_message", str(e))
        return out
    except ssl.SSLError as e:
        out["reachable"], out["valid"], out["error"] = True, False, str(e)[:120]
        return out
    except (OSError, socket.timeout) as e:
        out["error"] = e.__class__.__name__
        return out
    try:
        iss = dict(x[0] for x in cert.get("issuer", ()))
        sub = dict(x[0] for x in cert.get("subject", ()))
        out["issuer"] = iss.get("organizationName") or iss.get("commonName")
        out["subject"] = sub.get("commonName")
        nb, na = ssl.cert_time_to_seconds(cert["notBefore"]), ssl.cert_time_to_seconds(cert["notAfter"])
        out["age_days"] = round((time.time() - nb) / 86400, 1)
        out["days_left"] = round((na - time.time()) / 86400, 1)
    except Exception:
        pass
    return out


def domain_age(registered: str, timeout: float = 5.0) -> dict:
    out = {"checked": True, "age_days": None, "registered_on": None, "registrar": None, "error": None}
    try:
        r = requests.get(f"https://rdap.org/domain/{registered}", timeout=timeout, headers=UA)
        if r.status_code != 200:
            out["error"] = f"RDAP status {r.status_code}"
            return out
        data = r.json()
        for ev in data.get("events", []):
            if ev.get("eventAction") == "registration":
                d = dt.datetime.fromisoformat(ev["eventDate"].replace("Z", "+00:00"))
                out["registered_on"] = d.date().isoformat()
                out["age_days"] = (dt.datetime.now(dt.timezone.utc) - d).days
        for ent in data.get("entities", []):
            if "registrar" in ent.get("roles", []):
                try:
                    out["registrar"] = ent["vcardArray"][1][1][3]
                except Exception:
                    pass
    except Exception as e:
        out["error"] = e.__class__.__name__
    return out


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self._in_title, self.forms, self.links, self.iframes = "", False, [], [], []
        self.meta_refresh, self.text, self._skip, self._form = None, [], 0, None
        self.n_scripts = 0

    def handle_starttag(self, tag, attrs):
        a = {k: (v or "") for k, v in attrs}
        if tag == "title":
            self._in_title = True
        elif tag in ("script", "style"):
            self._skip += 1
            if tag == "script":
                self.n_scripts += 1
        elif tag == "form":
            self._form = {"action": a.get("action", ""), "method": a.get("method", "get").lower(), "has_password": False, "inputs": []}
            self.forms.append(self._form)
        elif tag == "input":
            t = a.get("type", "text").lower()
            if self._form is not None:
                self._form["inputs"].append(t)
                if t == "password":
                    self._form["has_password"] = True
            elif t == "password":
                self.forms.append({"action": "", "method": "js", "has_password": True, "inputs": ["password"]})
        elif tag == "a" and a.get("href"):
            self.links.append(a["href"])
        elif tag in ("iframe", "frame") and a.get("src"):
            self.iframes.append(a["src"])
        elif tag == "meta" and a.get("http-equiv", "").lower() == "refresh":
            self.meta_refresh = a.get("content", "")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag in ("script", "style") and self._skip:
            self._skip -= 1
        elif tag == "form":
            self._form = None

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip and len(self.text) < 400:
            s = data.strip()
            if s:
                self.text.append(s)


def fetch_page(url: str, max_hops: int = 5, timeout=(4, 6)) -> dict:
    out = {"checked": True, "fetched": False, "final_url": url, "chain": [], "status": None, "title": "", "forms": 0,
           "password_forms": 0, "form_external_action": False, "iframes": 0, "external_link_ratio": None,
           "meta_refresh": False, "n_scripts": 0, "text_sample": "", "error": None}
    cur = url
    try:
        for hop in range(max_hops + 1):
            pc = urlparse(cur)
            if pc.scheme not in ("http", "https") or not pc.hostname:
                out["error"] = "unsupported redirect target"
                return out
            if not host_is_safe_to_contact(pc.hostname):
                out["error"] = "host not contacted (private/unresolvable address)"
                return out
            r = requests.get(cur, headers={**UA, "Accept": "text/html"}, timeout=timeout, allow_redirects=False,
                             stream=True, verify=False)
            out["chain"].append({"url": cur, "status": r.status_code})
            if 300 <= r.status_code < 400 and r.headers.get("Location"):
                cur = urljoin(cur, r.headers["Location"])
                r.close()
                continue
            out["status"], out["final_url"] = r.status_code, cur
            ctype = r.headers.get("Content-Type", "")
            if "html" not in ctype.lower():
                out["error"] = f"not an HTML page ({ctype.split(';')[0] or 'unknown'})"
                r.close()
                return out
            raw = r.raw.read(400_000, decode_content=True)
            r.close()
            html = raw.decode(r.encoding or "utf-8", errors="ignore")
            pp = PageParser()
            pp.feed(html)
            fin = parse_url(cur)
            ext_links = 0
            for href in pp.links:
                try:
                    h = urlparse(urljoin(cur, href)).hostname or ""
                    if h and _tld(h).registered_domain != fin["registered"]:
                        ext_links += 1
                except Exception:
                    pass
            out.update({
                "fetched": True, "title": pp.title.strip()[:160], "forms": len(pp.forms),
                "password_forms": sum(1 for f in pp.forms if f["has_password"]),
                "iframes": len(pp.iframes), "n_scripts": pp.n_scripts, "meta_refresh": bool(pp.meta_refresh),
                "external_link_ratio": round(ext_links / len(pp.links), 2) if pp.links else None,
                "text_sample": " ".join(pp.text)[:400],
            })
            for f in pp.forms:
                if f["has_password"] and f["action"].startswith(("http://", "https://", "//")):
                    try:
                        if _tld(urlparse(urljoin(cur, f["action"])).hostname or "").registered_domain != fin["registered"]:
                            out["form_external_action"] = True
                    except Exception:
                        pass
            return out
        out["error"] = "too many redirects"
    except requests.RequestException as e:
        out["error"] = e.__class__.__name__
    except Exception as e:
        out["error"] = f"{e.__class__.__name__}: {e}"[:100]
    return out


# --------------------------------------------------------------------------------------
# 7. Decision layer: fuses ML probability with domain, DNS, TLS and page evidence
# --------------------------------------------------------------------------------------
LEVELS = [(30, "low", "Low risk"), (60, "medium", "Medium risk"), (80, "high", "High risk"), (100, "critical", "Critical risk")]
RECOMMENDATION = {
    "low": "No major warning signs were found. Stay alert - never share a password or OTP if something feels off.",
    "medium": "Proceed with caution. Do not enter passwords, OTPs or payment details unless you are certain this is the right website.",
    "high": "Avoid sensitive actions. Do not enter passwords, OTPs or card details on this website.",
    "critical": "Do not open or interact with this website. If you already entered a password or OTP, change it immediately and contact your bank or provider.",
}
HEADLINE = {
    "low": "This website looks safe.",
    "medium": "Be careful with this website.",
    "high": "This link may be a phishing website.",
    "critical": "Do not open or sign in to this website.",
}
CLASSIFICATION = {"low": "Legitimate (low risk)", "medium": "Suspicious", "high": "Likely phishing", "critical": "Phishing (critical risk)"}


def level_for(score: float) -> tuple:
    for top, key, label in LEVELS:
        if score <= top:
            return key, label
    return "critical", "Critical risk"


EVIDENCE_CAP = 55          # maximum evidence points added to the model probability
TRUST_OVERRIDE_POINTS = 25 # a well-known domain keeps its discount only while evidence stays below this
KAPPA_TRUSTED, KAPPA_BENIGN = 0.35, 0.55


def combine_score(p_fused: float, points: list, trusted: bool = False, benign_live: bool = False) -> tuple:
    """Eq. (3):  R = clip_[0,100]( kappa * ( 100*p + min(55, sum(points)) ) ).
    kappa = 0.35 for a well-known domain unless the evidence points reach TRUST_OVERRIDE_POINTS (a compromised or
    abused well-known domain is NOT discounted); kappa = 0.55 for live-verified benign evidence; otherwise 1."""
    evidence = min(sum(points), EVIDENCE_CAP)
    kappa = 1.0
    if trusted and evidence < TRUST_OVERRIDE_POINTS:
        kappa = KAPPA_TRUSTED
    elif benign_live and not trusted:
        kappa = KAPPA_BENIGN
    score = kappa * (100.0 * p_fused + evidence)
    return int(round(max(0.0, min(100.0, score)))), kappa


def typo_signals(p: dict, typo: dict) -> list:
    sig, b, d, host = [], typo.get("best_brand"), typo.get("intended"), p["registered"]
    if typo["is_brand"]:
        return sig
    if typo["homoglyph"]:
        sig.append({"text": f"The domain uses look-alike characters or digits to imitate '{b}' ({d}).", "points": 30, "source": "typo-squatting", "group": "typo"})
    elif typo["close_typo"]:
        sig.append({"text": f"The domain '{host}' is almost identical to '{d}' (possible typo-squatting).", "points": 28, "source": "typo-squatting", "group": "typo"})
    elif typo["brand_in_sub"]:
        sig.append({"text": f"The name '{b}' appears in the subdomain, but the real website is '{host}', not {d}.", "points": 28, "source": "domain mismatch", "group": "typo"})
    elif typo["brand_in_label"]:
        sig.append({"text": f"The domain combines the name '{b}' with extra words - a common impersonation pattern. The real site is {d}.", "points": 18, "source": "brand impersonation", "group": "typo"})
    elif typo["same_label_other_tld"]:
        sig.append({"text": f"The name matches '{b}' but the domain ending differs from the verified website {d}.", "points": 10, "source": "domain mismatch", "group": "typo"})
    if typo["brand_in_path"] and not typo["brand_in_sub"] and not typo["brand_in_label"]:
        sig.append({"text": f"The page address mentions '{b}' but the website is '{host}'.", "points": 8, "source": "domain mismatch", "group": "typo2"})
    return sig


def live_signals(p: dict, typo: dict, live: dict) -> tuple:
    sig, good = [], []
    dnsr, tls, age, page = live.get("dns"), live.get("tls"), live.get("whois"), live.get("page")
    if dnsr and dnsr.get("resolves") and dnsr.get("cname") and any(
            _tld(c).registered_domain in HOSTING_PLATFORMS for c in dnsr["cname"][:3]):
        sig.append({"text": "The domain points to a free hosting platform.", "points": 5, "source": "DNS", "group": "dns"})
    if dnsr and dnsr.get("resolves") and not dnsr.get("ns") and dnsr.get("method") == "dnspython" and not p["is_ip"]:
        sig.append({"text": "No nameserver information could be found for this domain.", "points": 3, "source": "DNS", "group": "dns"})
    if age and age.get("age_days") is not None:
        d = age["age_days"]
        if d < 14:
            sig.append({"text": f"The domain was registered only {d} day(s) ago.", "points": 25, "source": "domain age", "group": "age"})
        elif d < 90:
            sig.append({"text": f"The domain is very new (registered {d} days ago).", "points": 15, "source": "domain age", "group": "age"})
        elif d < 365:
            sig.append({"text": f"The domain is less than a year old ({d} days).", "points": 5, "source": "domain age", "group": "age"})
        elif d > 1095:
            good.append(f"The domain has existed for about {round(d / 365)} years.")
    if tls and tls.get("reachable"):
        if tls.get("valid") is False:
            sig.append({"text": f"The security certificate is not trusted ({tls.get('error') or 'verification failed'}).", "points": 12, "source": "TLS certificate", "group": "tls"})
        elif tls.get("age_days") is not None and tls["age_days"] < 7:
            sig.append({"text": "The security certificate was issued within the last 7 days.", "points": 6, "source": "TLS certificate", "group": "tls"})
        elif tls.get("valid"):
            good.append("The website presents a valid security certificate (this alone does not prove it is genuine).")
    elif tls is not None and p["scheme"] == "http" and dnsr and dnsr.get("resolves"):
        sig.append({"text": "The connection is not encrypted (HTTP only).", "points": 5, "source": "TLS certificate", "group": "tls"})
    if page and page.get("fetched"):
        pw = page["password_forms"]
        title_text = (page.get("title", "") + " " + page.get("text_sample", "")).lower()
        mentioned = [bl for bl, doms in BRANDS if len(bl) >= 5 and bl in title_text and p["registered"] not in doms
                     and not any(p["registered"] == d for d in doms)]
        if pw and page["form_external_action"]:
            sig.append({"text": "A password form sends what you type to a different website.", "points": 25, "source": "page analysis", "group": "page"})
        if pw and mentioned and p["registered"] not in BRAND_DOMAINS:
            sig.append({"text": f"The page asks for a password and mentions '{mentioned[0]}', but is not an official {mentioned[0]} website.", "points": 22, "source": "page analysis", "group": "page"})
        elif pw and not typo["is_brand"]:
            sig.append({"text": "The page contains a password / login form.", "points": 4, "source": "page analysis", "group": "page"})
        if page.get("meta_refresh"):
            sig.append({"text": "The page redirects automatically.", "points": 3, "source": "page analysis", "group": "page2"})
        if page.get("iframes", 0) >= 1 and pw:
            sig.append({"text": "The login page embeds content from another site (iframe).", "points": 6, "source": "page analysis", "group": "page2"})
        try:
            final = parse_url(page["final_url"])
            if final["registered"] != p["registered"] and len(page["chain"]) > 1:
                short = p["registered"] in SHORTENERS
                sig.append({"text": f"The link redirects to a different website ({final['registered']}).",
                            "points": 0 if short else 8, "source": "redirect", "group": "redirect"})
        except Exception:
            pass
    return sig, good


def assess_url(raw: str, live: bool = True, explain: bool = True) -> dict:
    t0 = time.perf_counter()
    p = parse_url(raw)
    typo = typo_analysis(p)
    f = url_features(p, typo)
    pred = ml_predict([feature_vector(f)], explain=explain)
    fused = float(pred["fused"][0])
    signals = typo_signals(p, typo)
    if f["hosting_platform"]:
        signals.append({"text": "The page is hosted on a free hosting / site-builder platform, which scammers often abuse.", "points": 6, "source": "hosting", "group": "host"})
    if f["shortener"]:
        signals.append({"text": "A link shortener hides the real destination.", "points": 8, "source": "URL", "group": "short"})
    livedata, good = {}, []
    if live and not p["is_ip"]:
        livedata["dns"] = dns_info(p["host"], p["registered"])
        if livedata["dns"]["resolves"] or livedata["dns"].get("method") == "socket" and not livedata["dns"]["nxdomain"]:
            results = {}
            ths = [threading.Thread(target=lambda: results.__setitem__("whois", domain_age(p["registered"])))]
            if host_is_safe_to_contact(p["host"]):          # never connect to private / loopback addresses
                ths += [threading.Thread(target=lambda: results.__setitem__("tls", tls_info(p["host"]))),
                        threading.Thread(target=lambda: results.__setitem__("page", fetch_page(p["url"])))]
            for t in ths:
                t.start()
            for t in ths:
                t.join(timeout=20)
            livedata.update(results)
    elif live and p["is_ip"]:
        livedata["page"] = fetch_page(p["url"])
        livedata["dns"] = {"checked": True, "resolves": True, "nxdomain": False, "a": [p["host"]], "aaaa": [], "cname": [], "mx": [], "ns": [], "ttl": None, "method": "ip"}
    if live:
        s2, good = live_signals(p, typo, livedata)
        signals += s2
    adj = min(sum(s["points"] for s in signals), EVIDENCE_CAP)
    # Only the protected brand domains are trusted by default. Trusting every legitimate training domain downgraded
    # almost all phishing hosted on popular domains (manuscript, Section VI-E); set PHISHGUARD_TRUST_TRAINING_DOMAINS=1
    # to restore the earlier behaviour.
    trust_training = os.environ.get("PHISHGUARD_TRUST_TRAINING_DOMAINS") == "1"
    trusted = (p["registered"] in BRAND_DOMAINS or (trust_training and p["registered"] in STORE.trusted)) and not f["hosting_platform"]
    benign = False
    # Strong benign evidence from live checks lowers an uncorroborated machine-learning suspicion.
    if live and not trusted and not signals and fused < 0.97:
        age_d = (livedata.get("whois") or {}).get("age_days")
        tls_ok = (livedata.get("tls") or {}).get("valid")
        pg_ = livedata.get("page") or {}
        benign = bool(age_d and age_d >= 730 and tls_ok and pg_.get("fetched") and not pg_.get("password_forms"))
    risk, kappa = combine_score(fused, [s["points"] for s in signals], trusted, benign)
    if kappa == KAPPA_TRUSTED:
        good.insert(0, "This is a well-known, widely used website.")
    elif kappa == KAPPA_BENIGN:
        good.append("Established domain with a valid certificate and no login form - this lowered the score.")
    key, label = level_for(risk)

    unverifiable = bool(live and livedata.get("dns") and not livedata["dns"]["resolves"] and not p["is_ip"])
    classification = CLASSIFICATION[key]
    if unverifiable and risk <= 60:
        classification = "Cannot be verified"
    flags = []
    if typo["kind"] in ("homoglyph", "typo", "brand_in_subdomain", "brand_in_domain") and not typo["is_brand"]:
        flags.append("Potential impersonation detected")
    if unverifiable:
        flags.append("Website could not be reached / domain does not resolve")
    if not live:
        flags.append("Quick check only (live DNS/TLS/page checks skipped)")
    if trusted and kappa == 1.0:
        flags.append("Well-known domain, but strong evidence of abuse was found - no discount applied")

    # Explainable AI: top positive SHAP contributions -> plain-language reasons
    contributions = []
    ml_reasons = []
    if pred["contrib"] is not None:
        row = pred["contrib"][0]
        order = np.argsort(-np.abs(row))[:12]
        contributions = [{"feature": FEATURES[i], "value": float(f[FEATURES[i]]), "contribution": round(float(row[i]), 3)} for i in order]
        typo_names = set(TYPO_FEATURES)
        for c in contributions:
            if fused >= 0.3 and c["contribution"] > 0.25 and c["feature"] not in typo_names:
                txt = ml_reason(c["feature"], f, p)
                if txt and txt not in ml_reasons:
                    ml_reasons.append(txt)
        ml_reasons = ml_reasons[:3]

    reasons = [{"text": s["text"], "source": s["source"], "points": s["points"]} for s in sorted(signals, key=lambda s: -s["points"]) if s["points"] > 0 or s["group"] == "redirect"]
    reasons += [{"text": t, "source": "machine learning", "points": None} for t in ml_reasons]
    if fused >= 0.5 and not ml_reasons:
        reasons.append({"text": f"CatBoost and XGBoost classify the address structure as phishing-like ({fused * 100:.0f}% probability).", "source": "machine learning", "points": None})
    if unverifiable:
        reasons.insert(0, {"text": "This domain does not currently resolve, so the website cannot be verified.", "source": "DNS", "points": None})
    if not reasons and key == "low":
        good.append("No suspicious patterns were found in the address.")

    rec = RECOMMENDATION[key]
    intended = typo["intended"] if (flags and "Potential impersonation detected" in flags) or typo["same_label_other_tld"] else None
    if intended:
        rec += f" Did you mean {intended}?"
    return {
        "type": "url", "input": raw.strip(), "url": p["url"], "host": p["host"], "registered_domain": p["registered"],
        "risk_score": risk, "level": key, "level_label": label, "classification": classification,
        "headline": HEADLINE[key] if not (unverifiable and risk <= 60) else "This website could not be verified.",
        "flags": flags, "reasons": reasons, "good_signs": good, "recommendation": rec,
        "did_you_mean": intended, "live_checked": bool(live),
        "ml": {"catboost": round(float(pred["catboost"][0]), 4), "xgboost": round(float(pred["xgboost"][0]), 4),
               "fused": round(fused, 4), "strategy": pred["strategy"]},
        "analyst": {"features": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in f.items()},
                    "contributions": contributions, "typo": typo, "signals": signals, "live": livedata,
                    "score_formula": f"risk = clip(kappa*(100*p ({fused * 100:.1f}) + evidence points ({adj}))), kappa = {kappa}",
                    "timestamp": utcnow(), "latency_ms": round((time.perf_counter() - t0) * 1000)},
    }

# --------------------------------------------------------------------------------------
# 8. E-mail analysis (headers, sender, body, links, attachments) + URL model for embedded links
# --------------------------------------------------------------------------------------
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.I)


class AnchorParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.anchors, self._href, self._txt, self.forms, self.text = [], None, [], 0, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and a.get("href"):
            self._href, self._txt = a["href"], []
        elif tag == "form":
            self.forms += 1

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.anchors.append((self._href, " ".join(self._txt).strip()))
            self._href = None

    def handle_data(self, data):
        if self._href is not None:
            self._txt.append(data.strip())
        self.text.append(data)


def _reg(domain: str) -> str:
    try:
        return _tld(domain.strip().lower()).registered_domain or domain.strip().lower()
    except Exception:
        return domain.strip().lower()


def analyze_email(raw: str, live: bool = False) -> dict:
    from email import message_from_string, policy
    from email.utils import parseaddr
    t0 = time.perf_counter()
    if not raw or len(raw.strip()) < 10:
        raise ValueError("Please paste the e-mail (ideally the full source including headers).")
    msg = message_from_string(raw, policy=policy.default)
    hdr = lambda k: str(msg.get(k, "") or "")
    headers_present = bool(hdr("From") or hdr("Received") or hdr("Subject") or hdr("Reply-To") or hdr("Return-Path"))
    plain, html, attachments = "", "", []
    if headers_present:
        for part in msg.walk():
            if part.is_multipart():
                continue
            fn, disp, ctype = part.get_filename(), part.get_content_disposition(), part.get_content_type()
            if fn or disp == "attachment":
                attachments.append(fn or "(unnamed)")
            if disp == "attachment":
                continue
            try:
                payload = part.get_content()
            except Exception:
                payload = ""
            if isinstance(payload, str):
                if ctype == "text/plain":
                    plain += payload + "\n"
                elif ctype == "text/html":
                    html += payload + "\n"
    else:
        plain = raw
        if re.search(r"<a\s", raw, re.I):
            html = raw
    ap = AnchorParser()
    if html:
        ap.feed(html)
    body_text = (plain + "\n" + " ".join(ap.text)).strip()
    low = body_text.lower() + " " + hdr("Subject").lower()

    ind = []                                   # indicators: {text, points, source}
    add = lambda text, pts, src: ind.append({"text": text, "points": pts, "source": src})

    from_name, from_addr = parseaddr(hdr("From"))
    from_dom = from_addr.split("@")[-1].lower() if "@" in from_addr else ""
    rt_name, rt_addr = parseaddr(hdr("Reply-To"))
    rt_dom = rt_addr.split("@")[-1].lower() if "@" in rt_addr else ""
    ret_dom = parseaddr(hdr("Return-Path"))[1].split("@")[-1].lower() if "@" in hdr("Return-Path") else ""
    from_reg = _reg(from_dom) if from_dom else ""

    if from_dom and rt_dom and _reg(rt_dom) != from_reg:
        add(f"The Reply-To address ({rt_dom}) is different from the sender ({from_dom}). Replies would go to someone else.", 18, "sender")
    if from_dom and ret_dom and _reg(ret_dom) != from_reg:
        add(f"The hidden Return-Path domain ({ret_dom}) does not match the sender domain.", 6, "sender")
    if from_dom:
        dn = re.sub(r"[^a-z0-9]", "", from_name.lower())
        for bl, doms in BRANDS:
            if len(bl) >= 4 and bl in dn and from_reg not in doms and not any(from_reg == d for d in doms):
                add(f"The sender's display name says '{from_name}', but the message actually comes from {from_dom}.", 22, "sender")
                break
        try:
            pf = parse_url(from_dom)
            tp = typo_analysis(pf)
            for s in typo_signals(pf, tp)[:1]:
                add("Sender domain: " + s["text"], min(s["points"], 30), "sender domain")
        except ValueError:
            pass

    auth_blob = " ".join(str(v) for k, v in msg.items() if k.lower() in ("authentication-results", "received-spf", "arc-authentication-results"))
    auth = {}
    for mech in ("spf", "dkim", "dmarc"):
        m = re.search(rf"\b{mech}\s*=\s*(pass|fail|softfail|neutral|none|temperror|permerror|policy)", auth_blob, re.I)
        if not m and mech == "spf":
            m = re.search(r"^\s*(pass|fail|softfail|neutral|none)\b", str(msg.get("Received-SPF", "")), re.I)
        auth[mech] = m.group(1).lower() if m else None
    if headers_present:
        if auth["spf"] in ("fail", "permerror"):
            add("SPF check failed: the sending server is not authorised to send mail for this domain.", 15, "authentication")
        elif auth["spf"] == "softfail":
            add("SPF check returned 'softfail' (sender not clearly authorised).", 8, "authentication")
        if auth["dkim"] in ("fail", "permerror"):
            add("DKIM signature check failed: the message may have been forged or altered.", 12, "authentication")
        if auth["dmarc"] in ("fail", "permerror"):
            add("DMARC check failed for the sender's domain.", 15, "authentication")
        if not any(auth.values()):
            add("The headers contain no SPF / DKIM / DMARC results, so the sender could not be verified.", 3, "authentication")

    urg = [w for w in URGENCY_WORDS if w in low]
    if len(urg) >= 2:
        add(f"The message uses urgent or threatening language ({', '.join(urg[:3])}).", 12, "language")
    elif urg:
        add(f"The message uses urgent language ('{urg[0]}').", 5, "language")
    cred = [w for w in CREDENTIAL_WORDS if w in low]
    if cred:
        add(f"The message asks for or mentions sensitive details ({', '.join(cred[:3])}).", 12 if len(cred) > 1 else 8, "language")
    if re.search(r"\bdear\s+(customer|user|member|client|account holder|sir|madam|valued)", low):
        add("The greeting is generic ('Dear customer') instead of using your name.", 5, "language")

    urls = []
    for href, text in ap.anchors:
        if href.lower().startswith(("http://", "https://")):
            urls.append(href)
            shown = re.search(r"((?:https?://)?(?:[a-z0-9\-]+\.)+[a-z]{2,})", text.lower())
            if shown:
                try:
                    shown_reg = _reg(urlparse(shown.group(1) if "://" in shown.group(1) else "http://" + shown.group(1)).hostname or "")
                    real_reg = _reg(urlparse(href).hostname or "")
                    if shown_reg and real_reg and shown_reg != real_reg:
                        add(f"A link shows '{shown.group(1)}' but actually leads to {real_reg}.", 22, "links")
                        break
                except Exception:
                    pass
    urls += [u.rstrip(".,;:") for u in URL_RE.findall(plain)]
    urls = list(dict.fromkeys(urls))[:8]
    url_results = []
    for u in urls:
        try:
            r = assess_url(u, live=live, explain=False)
            url_results.append({"url": u, "risk_score": r["risk_score"], "level": r["level"], "classification": r["classification"],
                                "top_reason": (r["reasons"][0]["text"] if r["reasons"] else None), "intended": r["did_you_mean"]})
        except Exception as e:
            url_results.append({"url": u, "error": str(e)})
    if any(x.get("risk_score", 0) >= 61 for x in url_results):
        worst = max((x for x in url_results if "risk_score" in x), key=lambda x: x["risk_score"])
        add(f"A link in the message looks dangerous: {worst['url'][:70]} ({worst['risk_score']}/100).", 0, "links")
    if any(urlparse(u).hostname and _IPV4.match(urlparse(u).hostname) for u in urls):
        add("A link uses a raw IP address instead of a website name.", 15, "links")
    if any(_reg(urlparse(u).hostname or "") in SHORTENERS for u in urls):
        add("A link uses a URL shortener that hides the real destination.", 8, "links")
    if ap.forms:
        add("The e-mail contains a form that collects information directly inside the message.", 12, "content")
    for fn in attachments:
        low_fn = fn.lower()
        ext = os.path.splitext(low_fn)[1]
        if re.search(r"\.(pdf|docx?|xlsx?|jpg|png|txt)\.(exe|scr|bat|js|vbs|lnk|html?|zip)$", low_fn):
            add(f"The attachment '{fn}' hides a program behind a document-like name.", 25, "attachment")
        elif ext in RISKY_EXTENSIONS:
            add(f"The attachment '{fn}' is a file type commonly used to deliver malware or fake login pages.", 18, "attachment")

    pts = sum(i["points"] for i in ind)
    ml_url = max((x["risk_score"] for x in url_results if "risk_score" in x), default=0)
    ml_part = 0.5 * ml_url if ml_url >= 40 else 0
    risk = int(round(min(100, pts + ml_part)))
    key, label = level_for(risk)
    reasons = [i for i in sorted(ind, key=lambda i: -i["points"]) if i["points"] > 0 or i["source"] == "links"]
    good = []
    if auth.get("spf") == "pass" and auth.get("dkim") == "pass":
        good.append("SPF and DKIM checks passed (this proves the server, not that the message is honest).")
    if auth.get("dmarc") == "pass":
        good.append("DMARC check passed for the sender's domain.")
    rec = RECOMMENDATION[key].replace("website", "message").replace("this message.", "this message.")
    if key in ("high", "critical"):
        rec = "Do not click links, open attachments or reply. If it claims to be from your bank or an organisation, contact them using the number or website you already know."
    elif key == "medium":
        rec = "Be careful. Do not click links or open attachments until you have confirmed the sender through another channel."
    return {
        "type": "email", "input": hdr("Subject") or "(no subject)", "risk_score": risk, "level": key, "level_label": label,
        "classification": {"low": "Legitimate (low risk)", "medium": "Suspicious", "high": "Likely phishing", "critical": "Phishing (critical risk)"}[key],
        "headline": {"low": "This e-mail looks fine.", "medium": "Be careful with this e-mail.",
                     "high": "This e-mail may be a phishing attempt.", "critical": "Do not click anything in this e-mail."}[key],
        "flags": ([] if headers_present else ["No headers found - sender checks skipped. Paste the full e-mail source for better results."]),
        "reasons": [{"text": r["text"], "source": r["source"], "points": r["points"] or None} for r in reasons],
        "good_signs": good, "recommendation": rec, "did_you_mean": None, "live_checked": bool(live),
        "ml": {"max_link_risk": ml_url, "links_checked": len(url_results)},
        "analyst": {
            "headers": {"From": hdr("From"), "Reply-To": hdr("Reply-To"), "Return-Path": hdr("Return-Path"), "Subject": hdr("Subject"),
                        "Date": hdr("Date"), "Received hops": len(msg.get_all("Received", []) or [])},
            "authentication": auth, "indicators": ind, "links": url_results, "attachments": attachments,
            "score_formula": f"risk = indicator points ({pts}) + 0.5 x worst link risk ({ml_part:.0f}) , capped at 100",
            "timestamp": utcnow(), "latency_ms": round((time.perf_counter() - t0) * 1000),
        },
    }

# --------------------------------------------------------------------------------------
# 9. Web dashboard (single embedded page)
# --------------------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhishGuard - check a link or e-mail</title>
<style>
:root{
  --ink:#12263a; --ink2:#46596b; --paper:#eef2f6; --surface:#ffffff; --rule:#cfd8e1; --accent:#1c5d99;
  --low:#1b7f5c; --medium:#b7791f; --high:#c2410c; --critical:#9b1c31;
  --low-bg:#e3f4ec; --medium-bg:#fbf0d9; --high-bg:#fde8dc; --critical-bg:#f9dfe4;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 var(--sans)}
a{color:var(--accent)}
:focus-visible{outline:3px solid #6aa5df;outline-offset:2px}
header{background:var(--ink);color:#fff;padding:18px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;justify-content:space-between}
.brand{font:700 26px/1 var(--serif);letter-spacing:.2px}
.brand small{display:block;font:400 14px/1.3 var(--sans);color:#b9c8d8;margin-top:6px;letter-spacing:0}
.head-right{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
.switch{display:inline-flex;border:1px solid #4a6178;border-radius:8px;overflow:hidden}
.switch button{background:transparent;color:#cfdbe8;border:0;padding:8px 14px;font:inherit;font-size:14px;cursor:pointer}
.switch button[aria-pressed=true]{background:#fff;color:var(--ink);font-weight:600}
.status{font-size:13px;color:#b9c8d8}
main{max-width:1120px;margin:0 auto;padding:24px;display:grid;grid-template-columns:minmax(300px,420px) 1fr;gap:24px;align-items:start}
@media (max-width:860px){main{grid-template-columns:1fr;padding:16px}}
.panel{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:20px}
.tabs{display:flex;gap:4px;border-bottom:1px solid var(--rule);margin:-4px 0 16px}
.tabs button{background:none;border:0;border-bottom:3px solid transparent;padding:8px 12px;font:inherit;font-weight:600;color:var(--ink2);cursor:pointer}
.tabs button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--accent)}
label{display:block;font-weight:600;margin-bottom:6px}
input[type=text],textarea{width:100%;padding:11px 12px;border:1px solid #9fb0c0;border-radius:8px;font:inherit;background:#fff;color:var(--ink)}
textarea{min-height:230px;resize:vertical;font:14px/1.45 var(--mono)}
.row{display:flex;align-items:center;gap:8px;margin:12px 0}
.row input{width:18px;height:18px}
.row label{margin:0;font-weight:400}
.hint{color:var(--ink2);font-size:14px;margin:6px 0 0}
button.go{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:12px 20px;font:inherit;font-weight:600;cursor:pointer;width:100%}
button.go:disabled{opacity:.6;cursor:progress}
.examples{margin-top:16px;font-size:14px;color:var(--ink2)}
.examples button{background:#eaf0f6;border:1px solid var(--rule);border-radius:999px;padding:4px 10px;margin:4px 6px 0 0;font:13px var(--mono);cursor:pointer;color:var(--ink)}
.empty{color:var(--ink2);padding:36px 8px;text-align:center}
.empty h2{font:600 22px var(--serif);color:var(--ink);margin:0 0 8px}
.verdict{border-radius:10px;padding:20px;border:1px solid var(--rule)}
.verdict.low{background:var(--low-bg);border-color:#a8d9c3}.verdict.medium{background:var(--medium-bg);border-color:#ebd29c}
.verdict.high{background:var(--high-bg);border-color:#f2bd9f}.verdict.critical{background:var(--critical-bg);border-color:#e7a4b0}
.v-top{display:flex;justify-content:space-between;gap:16px;align-items:flex-end;flex-wrap:wrap}
.v-head{font:600 clamp(24px,4vw,34px)/1.15 var(--serif);margin:0}
.v-score{font:700 56px/1 var(--serif);text-align:right}
.v-score small{font:400 16px var(--sans);color:var(--ink2)}
.low .v-score{color:var(--low)}.medium .v-score{color:var(--medium)}.high .v-score{color:var(--high)}.critical .v-score{color:var(--critical)}
.ruler{position:relative;height:12px;margin:22px 0 6px;border-radius:6px;display:flex;overflow:visible}
.ruler span{height:100%}
.ruler .s1{width:30%;background:var(--low);border-radius:6px 0 0 6px}.ruler .s2{width:30%;background:#d9a21b}
.ruler .s3{width:20%;background:var(--high)}.ruler .s4{width:20%;background:var(--critical);border-radius:0 6px 6px 0}
.pin{position:absolute;top:-7px;width:4px;height:26px;background:var(--ink);border-radius:2px;transform:translateX(-2px);box-shadow:0 0 0 2px #fff}
.scale{display:flex;font-size:12px;color:var(--ink2)}
.scale span:nth-child(1){width:30%}.scale span:nth-child(2){width:30%}.scale span:nth-child(3){width:20%}.scale span:nth-child(4){width:20%}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.chip{background:#fff;border:1px solid var(--rule);border-radius:999px;padding:3px 11px;font-size:13px}
.chip.warn{border-color:#c2410c;color:#7c2d0a;background:#fff4ec}
h3{font:600 20px var(--serif);margin:26px 0 10px}
ul.reasons{list-style:none;margin:0;padding:0}
ul.reasons li{padding:10px 0;border-top:1px solid var(--rule);display:flex;gap:12px;justify-content:space-between;align-items:flex-start}
ul.reasons li:first-child{border-top:0}
.src{flex:none;font-size:12px;color:var(--ink2);border:1px solid var(--rule);border-radius:6px;padding:1px 7px;background:#f6f9fb;white-space:nowrap}
.good li .src{background:var(--low-bg)}
.rec{border-left:5px solid var(--ink);background:#f6f9fb;padding:14px 16px;border-radius:0 8px 8px 0;margin-top:22px}
.dym{margin-top:16px;border:1px dashed var(--accent);border-radius:8px;padding:12px 14px;background:#f1f7fd}
.dym b{font-family:var(--mono)}
.analyst{display:none;margin-top:28px;border-top:3px solid var(--ink);padding-top:6px}
body.analyst-on .analyst{display:block}
table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow-x:auto}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:600;background:#f6f9fb;white-space:nowrap}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.bar{position:relative;height:10px;background:#eef2f6;border-radius:5px;min-width:140px}
.bar i{position:absolute;top:0;height:100%;border-radius:5px}
.bar .mid{position:absolute;left:50%;top:-2px;width:1px;height:14px;background:#7b8ea0}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;font-size:14px;margin:0}
.kv dt{color:var(--ink2)}.kv dd{margin:0;overflow-wrap:anywhere;font-family:var(--mono);font-size:13px}
details{margin-top:14px}summary{cursor:pointer;font-weight:600}
pre{background:#0f2133;color:#d7e4f1;padding:14px;border-radius:8px;overflow:auto;font-size:12px;max-height:340px}
.err{background:var(--critical-bg);border:1px solid #e7a4b0;border-radius:8px;padding:14px}
.small{font-size:13px;color:var(--ink2)}
@media (prefers-reduced-motion:no-preference){.pin{transition:left .5s ease-out}}
</style>
</head>
<body>
<header>
  <a class="brand" href="/" style="color:#fff;text-decoration:none">PhishGuard<small>Check a link or an e-mail before you trust it.</small></a>
  <div class="head-right">
    <nav style="display:flex;gap:12px;font-size:14px"><a style="color:#cfdbe8" href="/">Home</a><a style="color:#cfdbe8" href="/how-it-works">How it works</a><a style="color:#cfdbe8" href="/analyst">Analyst</a></nav>
    <span class="status" id="status">Connecting...</span>
    <div class="switch" role="group" aria-label="View">
      <button id="vSimple" aria-pressed="true">Simple view</button>
      <button id="vAnalyst" aria-pressed="false">Analyst view</button>
    </div>
  </div>
</header>
<main>
  <section class="panel" aria-label="Input">
    <div class="tabs" role="tablist">
      <button role="tab" id="tabLink" aria-selected="true">Link</button>
      <button role="tab" id="tabMail" aria-selected="false">E-mail</button>
      <button role="tab" id="tabModel" aria-selected="false">Model</button>
    </div>
    <div id="pLink">
      <label for="url">Website address</label>
      <input id="url" type="text" placeholder="kaarunya-login.com/verify" autocomplete="off" spellcheck="false">
      <div class="row"><input type="checkbox" id="liveUrl" checked><label for="liveUrl">Run live checks (DNS, certificate, domain age, page)</label></div>
      <p class="hint">Live checks take a few seconds. The page is only read, never run.</p>
      <button class="go" id="goUrl">Check link</button>
      <div class="examples">Try an example:<br>
        <button data-url="paypa1-secure-login.xyz">paypa1-secure-login.xyz</button><button data-url="microsoft-account-verify.com">microsoft-account-verify.com</button><button data-url="paypal.com.secure-verify.tk/signin.php">paypal.com.secure-verify.tk</button><button data-url="https://github.com/">github.com</button>
      </div>
    </div>
    <div id="pMail" hidden>
      <label for="mail">Paste the e-mail</label>
      <textarea id="mail" placeholder="Paste the full e-mail source (with headers such as From, Reply-To and Authentication-Results) or just the message text." spellcheck="false"></textarea>
      <div class="row"><input type="checkbox" id="liveMail"><label for="liveMail">Also run live checks on links</label></div>
      <button class="go" id="goMail">Check e-mail</button>
      <p class="hint">In Gmail: open the message, then More (three dots) - Show original. In Outlook: File - Properties - Internet headers.</p>
    </div>
    <div id="pModel" hidden><p class="small">Training results are shown on the right.</p></div>
  </section>
  <section class="panel" aria-live="polite" id="out">
    <div class="empty"><h2>Paste something on the left.</h2><div>You get a risk score from 0 to 100 and the reasons behind it.</div></div>
  </section>
</main>
<script>
const $=s=>document.querySelector(s);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=v=>(v*100).toFixed(1)+'%';
function setView(analyst){document.body.classList.toggle('analyst-on',analyst);$('#vAnalyst').setAttribute('aria-pressed',analyst);$('#vSimple').setAttribute('aria-pressed',!analyst);try{localStorage.setItem('pg_view',analyst?'a':'s')}catch(e){}}
$('#vSimple').onclick=()=>setView(false);$('#vAnalyst').onclick=()=>setView(true);
try{setView(localStorage.getItem('pg_view')==='a')}catch(e){}
function tab(name){for(const [k,id] of [['link','Link'],['mail','Mail'],['model','Model']]){$('#tab'+id).setAttribute('aria-selected',k===name);$('#p'+id).hidden=k!==name}if(name==='model')showModel()}
$('#tabLink').onclick=()=>tab('link');$('#tabMail').onclick=()=>tab('mail');$('#tabModel').onclick=()=>tab('model');
document.querySelectorAll('.examples button').forEach(b=>b.onclick=()=>{$('#url').value=b.dataset.url;checkUrl()});
$('#url').addEventListener('keydown',e=>{if(e.key==='Enter')checkUrl()});

async function api(path,body){
  const r=await fetch(path,{method:body?'POST':'GET',headers:{'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined});
  const j=await r.json().catch(()=>({error:'The server sent an unreadable answer.'}));
  if(!r.ok)throw new Error(j.error||('Request failed ('+r.status+')'));return j;
}
async function health(){try{const h=await api('/api/health');$('#status').textContent=h.models_ready?('Models ready - '+h.strategy.replace('_',' ')):'Models not trained';}catch(e){$('#status').textContent='Server not reachable'}}
health();

function busy(btn,on,txt){btn.disabled=on;btn.textContent=on?'Checking...':txt;$('#out').setAttribute('aria-busy',on)}
function showError(e){$('#out').innerHTML='<div class="err"><b>Could not complete the check.</b><br>'+esc(e.message)+'<br><span class="small">If this says the server is not reachable, make sure the PhishGuard window (terminal) is still open.</span></div>'}
async function checkUrl(){const v=$('#url').value.trim();if(!v)return;busy($('#goUrl'),true);try{render(await api('/api/analyze/url',{url:v,live:$('#liveUrl').checked}))}catch(e){showError(e)}busy($('#goUrl'),false,'Check link')}
async function checkMail(){const v=$('#mail').value;if(v.trim().length<10)return;busy($('#goMail'),true);try{render(await api('/api/analyze/email',{raw:v,live:$('#liveMail').checked}))}catch(e){showError(e)}busy($('#goMail'),false,'Check e-mail')}
$('#goUrl').onclick=checkUrl;$('#goMail').onclick=checkMail;

function li(t,src,pts){return '<li><span>'+esc(t)+'</span><span class="src">'+esc(src)+(pts?' +'+pts:'')+'</span></li>'}
function render(r){
  let h='<div class="verdict '+r.level+'"><div class="v-top"><div><p class="v-head">'+esc(r.headline)+'</p>'
   +'<div class="small" style="margin-top:6px">'+(r.type==='url'?esc(r.host):esc(r.input))+'</div></div>'
   +'<div class="v-score" aria-label="Risk score '+r.risk_score+' out of 100">'+r.risk_score+'<small> / 100</small></div></div>'
   +'<div class="ruler"><span class="s1"></span><span class="s2"></span><span class="s3"></span><span class="s4"></span><i class="pin" style="left:'+r.risk_score+'%"></i></div>'
   +'<div class="scale"><span>Low</span><span>Medium</span><span>High</span><span>Critical</span></div>'
   +'<div class="chips"><span class="chip"><b>'+esc(r.classification)+'</b></span>'+(r.flags||[]).map(f=>'<span class="chip warn">'+esc(f)+'</span>').join('')+'</div></div>';
  if(r.did_you_mean)h+='<div class="dym">Did you mean <b>'+esc(r.did_you_mean)+'</b>? Type the address yourself instead of following links.</div>';
  if(r.reasons.length){h+='<h3>Why we are warning you</h3><ul class="reasons">'+r.reasons.slice(0,6).map(x=>li(x.text,x.source,x.points)).join('')+'</ul>'}
  if(r.good_signs&&r.good_signs.length){h+='<h3>Reassuring signs</h3><ul class="reasons good">'+r.good_signs.map(x=>li(x,'ok')).join('')+'</ul>'}
  h+='<div class="rec"><b>What to do</b><br>'+esc(r.recommendation)+'</div>';
  h+='<div class="analyst">'+analystHtml(r)+'</div>';
  $('#out').innerHTML=h;$('#out').scrollIntoView({behavior:'smooth',block:'nearest'});
}
function kv(o){return '<dl class="kv">'+Object.entries(o).filter(([k,v])=>v!==null&&v!==undefined&&v!=='').map(([k,v])=>'<dt>'+esc(k)+'</dt><dd>'+esc(Array.isArray(v)?v.join(', ')||'-':typeof v==='object'?JSON.stringify(v):v)+'</dd>').join('')+'</dl>'}
function analystHtml(r){
  const a=r.analyst;let h='<h3>Analyst details</h3>';
  h+='<p class="small">'+esc(a.score_formula)+' &middot; '+esc(a.timestamp)+' &middot; '+a.latency_ms+' ms</p>';
  if(r.type==='url'){
    h+='<h3>Model probabilities</h3><table><tr><th>CatBoost</th><th>XGBoost</th><th>Fused ('+esc(r.ml.strategy.replace('_',' '))+')</th></tr><tr><td>'+pct(r.ml.catboost)+'</td><td>'+pct(r.ml.xgboost)+'</td><td><b>'+pct(r.ml.fused)+'</b></td></tr></table>';
    if(a.contributions.length){const m=Math.max(...a.contributions.map(c=>Math.abs(c.contribution)),0.01);
      h+='<h3>Explainable AI: what pushed the score (SHAP)</h3><p class="small">Right of the centre line = towards phishing. Left = towards legitimate. Units: log-odds.</p><table><tr><th>Feature</th><th class="n">Value</th><th>Influence</th><th class="n">SHAP</th></tr>'
      +a.contributions.map(c=>{const w=Math.abs(c.contribution)/m*50;const pos=c.contribution>=0;return '<tr><td>'+esc(c.feature)+'</td><td class="n">'+esc(c.value)+'</td><td><div class="bar"><span class="mid"></span><i style="'+(pos?'left:50%':'right:50%')+';width:'+w+'%;background:'+(pos?'var(--high)':'var(--low)')+'"></i></div></td><td class="n">'+(pos?'+':'')+c.contribution+'</td></tr>'}).join('')+'</table>'}
    const t=a.typo;h+='<h3>Typo-squatting analysis</h3>'+kv({'Verified brand domain':t.is_brand?'yes':'no','Closest brand':t.best_brand,'Intended domain':t.intended,'Pattern':t.kind,'Edit distance (closest brand)':t.min_dist,'Similarity (0-1)':t.max_sim});
    const L=a.live||{};
    if(L.dns)h+='<h3>DNS</h3>'+kv({'Resolves':L.dns.resolves?'yes':'no','A':L.dns.a,'AAAA':L.dns.aaaa,'CNAME':L.dns.cname,'MX':L.dns.mx,'Nameservers':L.dns.ns,'TTL':L.dns.ttl});
    if(L.tls)h+='<h3>TLS certificate</h3>'+kv({'Reachable on 443':L.tls.reachable?'yes':'no','Trusted':L.tls.valid===null?'-':(L.tls.valid?'yes':'no'),'Problem':L.tls.error,'Issuer':L.tls.issuer,'Subject':L.tls.subject,'Certificate age (days)':L.tls.age_days,'Days left':L.tls.days_left});
    if(L.whois)h+='<h3>Domain registration (RDAP)</h3>'+kv({'Registered on':L.whois.registered_on,'Age (days)':L.whois.age_days,'Registrar':L.whois.registrar,'Note':L.whois.error});
    if(L.page)h+='<h3>Page</h3>'+kv({'Fetched':L.page.fetched?'yes':'no','Final URL':L.page.final_url,'Redirect hops':(L.page.chain||[]).length-1,'Title':L.page.title,'Forms':L.page.forms,'Password forms':L.page.password_forms,'Form posts to other site':L.page.form_external_action?'yes':'no','Iframes':L.page.iframes,'External link ratio':L.page.external_link_ratio,'Problem':L.page.error});
    h+='<details><summary>All extracted features</summary>'+kv(a.features)+'</details>';
  }else{
    h+='<h3>Headers</h3>'+kv(a.headers)+'<h3>Authentication</h3>'+kv(a.authentication);
    if(a.links.length)h+='<h3>Links found</h3><table><tr><th>URL</th><th class="n">Risk</th><th>Result</th></tr>'+a.links.map(l=>'<tr><td>'+esc(l.url)+'</td><td class="n">'+esc(l.risk_score??'-')+'</td><td>'+esc(l.classification||l.error||'')+'</td></tr>').join('')+'</table>';
    if(a.attachments.length)h+='<h3>Attachments</h3>'+kv({Files:a.attachments});
    h+='<h3>All indicators</h3><table><tr><th>Indicator</th><th>Source</th><th class="n">Points</th></tr>'+a.indicators.map(i=>'<tr><td>'+esc(i.text)+'</td><td>'+esc(i.source)+'</td><td class="n">'+i.points+'</td></tr>').join('')+'</table>';
  }
  h+='<details><summary>Raw JSON</summary><pre>'+esc(JSON.stringify(r,null,2))+'</pre></details>';
  return h;
}
async function showModel(){
  try{const m=await api('/api/model');
    const rows=Object.entries(m.metrics).map(([k,v])=>'<tr><td>'+esc(k)+'</td>'+['accuracy','precision','recall','f1','roc_auc','fpr'].map(x=>'<td class="n">'+v[x].toFixed(4)+'</td>').join('')+'<td class="n">'+(v.inference_ms_per_url||0).toFixed(4)+'</td></tr>').join('');
    const ab=Object.entries(m.ablation).map(([k,v])=>'<tr><td>'+esc(k)+'</td><td class="n">'+v.f1.toFixed(4)+'</td><td class="n">'+v.roc_auc.toFixed(4)+'</td><td class="n">'+v.fpr.toFixed(4)+'</td></tr>').join('');
    const mx=Math.max(...m.top_features.map(t=>t[1]));
    let h='<h3 style="margin-top:0">Model results</h3>'+(m.synthetic?'<div class="err"><b>Synthetic demo data.</b> These numbers are not scientific results. Run training again with internet access.</div>':'')
     +'<p class="small">Data: '+esc(m.data_source)+'<br>Samples: '+m.n_samples+' (train '+m.n_train+' / validation '+m.n_val+' / test '+m.n_test+'). Split is grouped by domain. Trained '+esc(m.trained_at)+'. Deployed model: <b>'+esc(m.strategy.replace('_',' '))+'</b>.</p>'
     +'<table><tr><th>Model (test set)</th><th class="n">Accuracy</th><th class="n">Precision</th><th class="n">Recall</th><th class="n">F1</th><th class="n">ROC-AUC</th><th class="n">FPR</th><th class="n">ms / URL</th></tr>'+rows+'</table>'
     +'<h3>Ablation: do typo-squatting features help?</h3><table><tr><th>Feature set</th><th class="n">F1</th><th class="n">ROC-AUC</th><th class="n">FPR</th></tr>'+ab+'</table>'
     +'<h3>Most influential features (mean |SHAP|)</h3><table>'+m.top_features.map(t=>'<tr><td>'+esc(t[0])+'</td><td style="width:55%"><div class="bar"><i style="left:0;width:'+(t[1]/mx*100)+'%;background:var(--accent)"></i></div></td><td class="n">'+t[1].toFixed(3)+'</td></tr>').join('')+'</table>'
     +'<p class="small" style="margin-top:18px">Notes: (1) HTTPS is deliberately not a model feature - it is not proof of safety. (2) Live DNS / domain-age / page signals do not exist for historical URL lists, so they are applied in the decision layer, not trained on. (3) Random Forest and LightGBM are reference baselines only and are not used in the deployed pipeline. (4) Risk thresholds (30 / 60 / 80) are design choices and should be validated on your own data.</p>';
    $('#out').innerHTML=h;
  }catch(e){showError(e)}
}
</script>
</body>
</html>
"""

# --------------------------------------------------------------------------------------
# 9b. Website pages (shared layout): Home, Check, How it works, Analyst dashboard
# --------------------------------------------------------------------------------------
SITE_CSS = r"""
:root{--ink:#12263a;--ink2:#46596b;--paper:#eef2f6;--surface:#fff;--rule:#cfd8e1;--accent:#1c5d99;--low:#1b7f5c;--medium:#b7791f;--high:#c2410c;--critical:#9b1c31;
--serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;--sans:system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;--mono:ui-monospace,Menlo,Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--sans)}a{color:var(--accent)}
:focus-visible{outline:3px solid #6aa5df;outline-offset:2px}
header.site{background:var(--ink);padding:14px 24px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}
.site .brand{font:700 24px var(--serif);color:#fff;text-decoration:none}
.site nav a{color:#cfdbe8;text-decoration:none;padding:8px 12px;border-radius:6px;font-size:15px}.site nav a[aria-current=page],.site nav a:hover{background:#fff;color:var(--ink)}
.wrap{max-width:1040px;margin:0 auto;padding:32px 24px}
.hero{padding:56px 0 36px}.hero h1{font:700 clamp(34px,6vw,58px)/1.08 var(--serif);margin:0 0 16px;max-width:15ch}
.hero p{font-size:19px;color:var(--ink2);max-width:60ch;margin:0 0 24px}
.btn{display:inline-block;background:var(--accent);color:#fff;padding:12px 22px;border-radius:8px;text-decoration:none;font-weight:600;margin:0 10px 10px 0}.btn.alt{background:#fff;color:var(--ink);border:1px solid var(--rule)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px;margin:24px 0}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:10px;padding:20px}.card h3,.wrap h2{font-family:var(--serif)}.card h3{margin:0 0 6px;font-size:20px}
.wrap h2{font-size:28px;margin:40px 0 12px}
.sample{border:1px solid #e7a4b0;background:#f9dfe4;border-radius:10px;padding:20px;display:flex;gap:20px;align-items:center;flex-wrap:wrap}
.sample .n{font:700 56px var(--serif);color:var(--critical)}.sample code{font-family:var(--mono)}
ol.flow{counter-reset:s;list-style:none;padding:0}ol.flow li{counter-increment:s;background:var(--surface);border:1px solid var(--rule);border-radius:8px;padding:12px 14px 12px 52px;margin:8px 0;position:relative}
ol.flow li:before{content:counter(s);position:absolute;left:14px;top:10px;width:26px;height:26px;border-radius:50%;background:var(--ink);color:#fff;text-align:center;font-size:14px;line-height:26px}
table{border-collapse:collapse;width:100%;font-size:14px;background:#fff;display:block;overflow-x:auto}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--rule)}th{background:#f6f9fb}.n{text-align:right}
.lv{display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;color:#fff}.lv.low{background:var(--low)}.lv.medium{background:var(--medium)}.lv.high{background:var(--high)}.lv.critical{background:var(--critical)}
.stat{font:700 38px var(--serif)}.small{font-size:13px;color:var(--ink2)}
footer{max-width:1040px;margin:0 auto;padding:24px;color:var(--ink2);font-size:13px;border-top:1px solid var(--rule)}
"""


def site_page(title: str, active: str, body: str, script: str = "") -> str:
    links = [("/", "Home"), ("/check", "Check"), ("/how-it-works", "How it works"), ("/analyst", "Analyst")]
    nav = "".join(f'<a href="{h}"{" aria-current=page" if h == active else ""}>{t}</a>' for h, t in links)
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{title} - PhishGuard</title><style>{SITE_CSS}</style></head><body>'
            f'<header class="site"><a class="brand" href="/">PhishGuard</a><nav>{nav}</nav></header>{body}'
            '<footer>PhishGuard runs on your own computer. Links and e-mails you check are not sent to any third-party AI service. '
            'Risk scores are decision support, not proof.</footer>'
            f'<script>{script}</script></body></html>')


HOME_BODY = r"""<div class="wrap"><section class="hero"><h1>Know before you click.</h1>
<p>PhishGuard checks links, websites and e-mails with CatBoost and XGBoost, live DNS and certificate checks, and typo-squatting detection. Then it tells you why, in plain language.</p>
<a class="btn" href="/check">Check a link or e-mail</a><a class="btn alt" href="/analyst">Analyst dashboard</a></section>
<div class="sample"><div class="n">92</div><div><b>paypa1-secure-login.xyz</b><br>Possible typo-squatting of <code>paypal.com</code>. Login keyword in the domain. New domain, unusual infrastructure.<br><span class="small">Example of a result. Do not enter passwords or OTPs.</span></div></div>
<div class="grid"><div class="card"><h3>Multi-modal</h3>URLs, live websites and e-mails (headers, sender, Reply-To, SPF/DKIM/DMARC, links, attachments) in one framework.</div>
<div class="card"><h3>Typo-squatting</h3>Edit distance, look-alike characters and brand-in-subdomain tricks, with a "Did you mean...?" suggestion.</div>
<div class="card"><h3>Explainable</h3>Every score comes with reasons. Normal users see 2 to 4 short reasons. Analysts see SHAP values, features and raw evidence.</div>
<div class="card"><h3>Browser extension</h3>A separate Chrome extension shows a green, amber or red badge on every site you visit.</div></div>
<h2>Model results</h2><div class="grid" id="stats"><div class="card small">Loading model results...</div></div></div>"""
HOME_JS = r"""fetch('/api/model').then(r=>r.json()).then(m=>{const v=m.metrics['CatBoost + XGBoost (soft vote)'];
const c=(l,x)=>'<div class="card"><div class="stat">'+x+'</div>'+l+'</div>';
document.getElementById('stats').innerHTML=c('Accuracy',(v.accuracy*100).toFixed(1)+'%')+c('F1-score',v.f1.toFixed(3))+c('ROC-AUC',v.roc_auc.toFixed(3))+c('False-positive rate',(v.fpr*100).toFixed(1)+'%')
+(m.synthetic?'<div class="card small" style="grid-column:1/-1">Synthetic demo data. Not scientific results.</div>':'<div class="card small" style="grid-column:1/-1">Held-out test set, split by domain. Data: '+m.data_source.replace(/</g,'&lt;')+'</div>')}).catch(()=>{document.getElementById('stats').innerHTML=''});"""

HOW_BODY = r"""<div class="wrap"><h2 style="margin-top:0">How PhishGuard decides</h2>
<ol class="flow"><li><b>Normalise and parse</b> the address, extract the real registered domain.</li>
<li><b>Live DNS</b>: A/AAAA, CNAME, MX and nameserver records. Unreachable domains are reported as "cannot be verified".</li>
<li><b>Certificate and domain age</b>: TLS trust and age, registration date (RDAP). HTTPS alone is never treated as proof of safety.</li>
<li><b>Typo-squatting</b>: edit distance, look-alike characters and brand names hidden in subdomains, compared with a list of protected brands.</li>
<li><b>Page analysis</b>: login forms, forms that send data to another site, brand names in the title, redirects. The page is read, never run.</li>
<li><b>CatBoost</b> estimates the phishing probability from URL features; XGBoost is trained alongside as a reference (the soft vote of both can be enabled).</li>
<li><b>Decision layer</b>: probability plus independent evidence gives the 0 to 100 risk score.</li>
<li><b>Explainable AI</b>: SHAP values and rule evidence become plain-language reasons.</li></ol>
<h2>Risk score</h2><table><tr><th>Score</th><th>Level</th><th>What to do</th></tr>
<tr><td>0 - 30</td><td><span class="lv low">Low</span></td><td>Generally safe</td></tr><tr><td>31 - 60</td><td><span class="lv medium">Medium</span></td><td>Proceed with caution</td></tr>
<tr><td>61 - 80</td><td><span class="lv high">High</span></td><td>Avoid sensitive actions</td></tr><tr><td>81 - 100</td><td><span class="lv critical">Critical</span></td><td>Do not access or interact</td></tr></table>
<p class="small">These thresholds are design choices and should be validated on your own data.</p>
<h2>Similar is not the same as malicious</h2><p>A domain that looks like a known brand is flagged as <b>potential impersonation</b>. It is only called phishing when the machine-learning models and other evidence agree.</p>
<h2>E-mails</h2><p>Headers (From, Reply-To, Return-Path, SPF/DKIM/DMARC), urgent or credential-seeking language, link text that hides the real destination, risky attachments, and every embedded link run through the URL model.</p></div>"""

ANALYST_BODY = r"""<div class="wrap"><h2 style="margin-top:0">Analyst dashboard</h2>
<p class="small">Scans made since this server started (kept in memory only). Refreshes every 10 seconds.</p>
<div class="grid" id="cards"></div><h2>Recent scans</h2><table id="recent"><tr><th>Time (UTC)</th><th>Type</th><th>Target</th><th class="n">Score</th><th>Level</th><th>Result</th></tr></table>
<h2>Models</h2><table id="models"></table><p><a href="/check">Run a new check</a></p></div>"""
ANALYST_JS = r"""const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function load(){try{const s=await (await fetch('/api/stats')).json();
const c=(l,x)=>'<div class="card"><div class="stat">'+x+'</div>'+l+'</div>';
document.getElementById('cards').innerHTML=c('Scans',s.total)+c('High or critical',(s.by_level.high||0)+(s.by_level.critical||0))+c('Medium',s.by_level.medium||0)+c('Low',s.by_level.low||0)+c('Average time (ms)',s.avg_ms);
document.getElementById('recent').innerHTML='<tr><th>Time (UTC)</th><th>Type</th><th>Target</th><th class="n">Score</th><th>Level</th><th>Result</th></tr>'+(s.recent.map(r=>'<tr><td>'+esc(r.ts)+'</td><td>'+esc(r.type)+(r.live?' (live)':'')+'</td><td>'+esc(r.target)+'</td><td class="n">'+r.score+'</td><td><span class="lv '+r.level+'">'+r.level+'</span></td><td>'+esc(r.classification)+'</td></tr>').join('')||'<tr><td colspan="6" class="small">No scans yet.</td></tr>');
}catch(e){}}
async function models(){try{const m=await (await fetch('/api/model')).json();
document.getElementById('models').innerHTML='<tr><th>Model</th><th class="n">Acc</th><th class="n">Prec</th><th class="n">Recall</th><th class="n">F1</th><th class="n">AUC</th><th class="n">FPR</th><th class="n">ms/URL</th></tr>'+Object.entries(m.metrics).map(([k,v])=>'<tr><td>'+esc(k)+'</td>'+['accuracy','precision','recall','f1','roc_auc','fpr'].map(x=>'<td class="n">'+v[x].toFixed(4)+'</td>').join('')+'<td class="n">'+(v.inference_ms_per_url||0).toFixed(3)+'</td></tr>').join('')}catch(e){}}
load();models();setInterval(load,10000);"""

EXT_OPTIONS_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>PhishGuard settings</title><style>
body{font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;max-width:520px;margin:40px auto;padding:0 16px;color:#12263a}
h1{font:700 26px Georgia,serif}input[type=text]{width:100%;padding:9px;border:1px solid #9fb0c0;border-radius:6px;font:inherit}
button{margin-top:14px;padding:9px 16px;border:0;border-radius:6px;background:#1c5d99;color:#fff;font:inherit;cursor:pointer}p{color:#46596b}#msg{margin-top:12px;font-weight:600}
</style></head><body><h1>PhishGuard settings</h1><label for="s"><b>PhishGuard server address</b></label>
<input id="s" type="text" spellcheck="false"><p>Where phishguard.py is running. Default: http://127.0.0.1:__PORT__</p>
<label><input id="a" type="checkbox"> Check every page automatically</label><br>
<button id="save">Save</button> <button id="test" style="background:#46596b">Test connection</button><div id="msg"></div><script src="options.js"></script></body></html>
"""
EXT_OPTIONS_JS = r"""const $ = id => document.getElementById(id), DEF = "http://127.0.0.1:__PORT__";
chrome.storage.sync.get({server: DEF, auto: true}).then(s => { $("s").value = s.server; $("a").checked = s.auto; });
const say = (t, ok) => { $("msg").textContent = t; $("msg").style.color = ok ? "#1b7f5c" : "#9b1c31"; };
$("save").onclick = async () => {
  const server = $("s").value.trim().replace(/\/+$/, "");
  try {
    const u = new URL(server);
    if (!["127.0.0.1", "localhost"].includes(u.hostname)) { const ok = await chrome.permissions.request({origins: [u.origin + "/*"]}); if (!ok) return say("Permission was not granted.", false); }
    await chrome.storage.sync.set({server, auto: $("a").checked}); say("Saved.", true);
  } catch (e) { say("Please enter a valid address, for example " + DEF, false); }
};
$("test").onclick = async () => { try { const r = await fetch($("s").value.trim().replace(/\/+$/, "") + "/api/health"); const j = await r.json(); say(j.models_ready ? "Connected. Models ready." : "Connected, but models are not trained.", j.models_ready); } catch (e) { say("Cannot reach the server.", false); } };
"""

# --------------------------------------------------------------------------------------
# 10. Chrome extension (written to phishguard_data/chrome_extension on demand)
# --------------------------------------------------------------------------------------
EXT_BACKGROUND = r"""let API = "http://127.0.0.1:__PORT__", AUTO = true;
const ready = chrome.storage.sync.get({server: API, auto: true}).then(s => { API = s.server.replace(/\/+$/, ""); AUTO = s.auto; });
chrome.storage.onChanged.addListener(c => { if (c.server) API = c.server.newValue.replace(/\/+$/, ""); if (c.auto) AUTO = c.auto.newValue; });
const BADGE = {low: ["OK", "#1b7f5c"], medium: ["MED", "#b7791f"], high: ["HIGH", "#c2410c"], critical: ["STOP", "#9b1c31"]};
const lastUrl = {};

async function analyze(url, live) {
  await ready;
  const r = await fetch(API + "/api/analyze/url", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({url, live})});
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}
function badge(tabId, res) {
  const [text, color] = res ? BADGE[res.level] : ["?", "#6b7280"];
  chrome.action.setBadgeText({tabId, text});
  chrome.action.setBadgeBackgroundColor({tabId, color});
}
function skip(url) {
  try {
    const u = new URL(url);
    if (!/^https?:$/.test(u.protocol)) return true;
    if (u.hostname === "localhost" || u.hostname === "127.0.0.1" || u.hostname.endsWith(".local")) return true;
    return false;
  } catch (e) { return true; }
}
async function check(tabId, url) {
  await ready;
  if (!AUTO) return;
  if (skip(url)) { chrome.action.setBadgeText({tabId, text: ""}); return; }
  if (lastUrl[tabId] === url) return;
  lastUrl[tabId] = url;
  const key = "tab" + tabId;
  try {
    const quick = await analyze(url, false);
    await chrome.storage.local.set({[key]: quick});
    badge(tabId, quick);
    const full = await analyze(url, true);
    if (lastUrl[tabId] === url) { await chrome.storage.local.set({[key]: full}); badge(tabId, full); }
  } catch (e) { badge(tabId, null); }
}
chrome.tabs.onUpdated.addListener((tabId, info, tab) => { if (info.status === "complete" && tab.url) check(tabId, tab.url); });
chrome.tabs.onActivated.addListener(async ({tabId}) => { const t = await chrome.tabs.get(tabId); if (t.url) check(tabId, t.url); });
chrome.tabs.onRemoved.addListener(tabId => { delete lastUrl[tabId]; chrome.storage.local.remove("tab" + tabId); });
"""

EXT_POPUP_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><style>
:root{--ink:#12263a;--ink2:#46596b;--rule:#cfd8e1;--low:#1b7f5c;--medium:#b7791f;--high:#c2410c;--critical:#9b1c31}
body{margin:0;width:350px;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif;color:var(--ink);background:#fff}
.top{padding:14px 16px;color:#fff}.low{background:var(--low)}.medium{background:var(--medium)}.high{background:var(--high)}.critical{background:var(--critical)}.none{background:#5b6b7b}
.top h1{font:700 17px/1.25 Georgia,"Palatino Linotype",serif;margin:0 0 4px}.top .h{font-size:12px;opacity:.9;overflow-wrap:anywhere}
.score{float:right;font:700 30px/1 Georgia,serif}.score small{font:12px system-ui}
.body{padding:12px 16px}ul{margin:6px 0 10px;padding-left:18px}li{margin:4px 0}
.dym{background:#f1f7fd;border:1px dashed #1c5d99;border-radius:6px;padding:8px 10px;margin:8px 0}
.rec{border-left:4px solid var(--ink);background:#f6f9fb;padding:8px 10px;margin:10px 0;font-size:13px}
button,a.b{display:inline-block;font:inherit;font-size:13px;border:1px solid var(--rule);background:#eef2f6;color:var(--ink);padding:6px 10px;border-radius:6px;cursor:pointer;text-decoration:none;margin-right:6px}
.s{font-size:12px;color:var(--ink2)}
</style></head><body><div id="app"><div class="top none"><h1>PhishGuard</h1><div class="h">Checking...</div></div></div><script src="popup.js"></script></body></html>
"""

EXT_POPUP_JS = r"""let API = "http://127.0.0.1:__PORT__";
const ready = chrome.storage.sync.get({server: API}).then(s => { API = s.server.replace(/\/+$/, ""); });
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const app = document.getElementById("app");
function render(r, tab) {
  const reasons = (r.reasons || []).slice(0, 4).map(x => "<li>" + esc(x.text) + "</li>").join("");
  const good = (r.good_signs || []).slice(0, 2).map(x => "<li>" + esc(x) + "</li>").join("");
  app.innerHTML = '<div class="top ' + r.level + '"><span class="score">' + r.risk_score + '<small>/100</small></span><h1>' + esc(r.headline) + '</h1><div class="h">' + esc(r.host) + ' - ' + esc(r.classification) + '</div></div>' +
    '<div class="body">' + (r.flags && r.flags.length ? '<div class="s">' + r.flags.map(esc).join(" | ") + '</div>' : "") +
    (reasons ? "<b>Why</b><ul>" + reasons + "</ul>" : (good ? "<b>Reassuring signs</b><ul>" + good + "</ul>" : "")) +
    (r.did_you_mean ? '<div class="dym">Did you mean <b>' + esc(r.did_you_mean) + '</b>?</div>' : "") +
    '<div class="rec">' + esc(r.recommendation) + '</div>' +
    '<button id="full">' + (r.live_checked ? "Re-run live check" : "Run full live check") + '</button><a class="b" id="dash" href="#">Open dashboard</a></div>';
  document.getElementById("full").onclick = async () => {
    app.querySelector(".h").textContent = "Running live checks...";
    try { const res = await fetch(API + "/api/analyze/url", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({url: tab.url, live: true})}); const j = await res.json(); await chrome.storage.local.set({["tab" + tab.id]: j}); render(j, tab); } catch (e) { fail(); }
  };
  document.getElementById("dash").onclick = () => chrome.tabs.create({url: API + "/check"});
}
function fail() { app.innerHTML = '<div class="top none"><h1>PhishGuard is not running</h1><div class="h">Start it on your computer with: python phishguard.py</div></div>'; }
(async () => {
  await ready;
  const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
  if (!tab || !/^https?:/.test(tab.url || "")) { app.innerHTML = '<div class="top none"><h1>Nothing to check</h1><div class="h">Open a normal website (http or https).</div></div>'; return; }
  const key = "tab" + tab.id;
  const st = await chrome.storage.local.get(key);
  if (st[key]) { render(st[key], tab); return; }
  try { const res = await fetch(API + "/api/analyze/url", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({url: tab.url, live: false})}); if (!res.ok) throw 0; render(await res.json(), tab); } catch (e) { fail(); }
})();
"""


def _png(size: int, rgb: tuple) -> bytes:
    rows = []
    c, r = (size - 1) / 2, size * 0.47
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            d = math.hypot(x - c, y - c)
            px = (255, 255, 255, 255) if d <= r * 0.42 else ((*rgb, 255) if d <= r else (0, 0, 0, 0))
            row += bytes(px)
        rows.append(bytes(row))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


def write_extension(port: int) -> Path:
    d = BASE / "chrome_extension"
    d.mkdir(parents=True, exist_ok=True)
    manifest = {
        "manifest_version": 3, "name": "PhishGuard", "version": VERSION,
        "description": "Checks the website you are visiting with the local PhishGuard CatBoost + XGBoost service.",
        "permissions": ["tabs", "storage"], "host_permissions": ["http://127.0.0.1/*", "http://localhost/*"],
        "optional_host_permissions": ["http://*/*", "https://*/*"], "options_ui": {"page": "options.html", "open_in_tab": True},
        "background": {"service_worker": "background.js"},
        "action": {"default_popup": "popup.html", "default_title": "PhishGuard",
                   "default_icon": {"16": "icon16.png", "48": "icon48.png", "128": "icon128.png"}},
        "icons": {"16": "icon16.png", "48": "icon48.png", "128": "icon128.png"},
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (d / "background.js").write_text(EXT_BACKGROUND.replace("__PORT__", str(port)), encoding="utf-8")
    (d / "popup.html").write_text(EXT_POPUP_HTML, encoding="utf-8")
    (d / "popup.js").write_text(EXT_POPUP_JS.replace("__PORT__", str(port)), encoding="utf-8")
    (d / "options.html").write_text(EXT_OPTIONS_HTML.replace("__PORT__", str(port)), encoding="utf-8")
    (d / "options.js").write_text(EXT_OPTIONS_JS.replace("__PORT__", str(port)), encoding="utf-8")
    for s in (16, 48, 128):
        (d / f"icon{s}.png").write_bytes(_png(s, (28, 93, 153)))
    with zipfile.ZipFile(BASE / "phishguard-extension.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()):
            z.write(f, f.name)
    return d


# --------------------------------------------------------------------------------------
# 11. Web server / REST API
# --------------------------------------------------------------------------------------
def create_app(port: int):
    from flask import Flask, Response, jsonify, request
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    cache, lock = {}, threading.Lock()

    @app.before_request
    def guard():                                   # blocks DNS-rebinding style access from web pages
        if request.host not in allowed_hosts:
            return jsonify(error="Forbidden host"), 403

    @app.after_request
    def headers(resp):
        origin = request.headers.get("Origin", "")
        if origin.startswith("chrome-extension://") or origin in {f"http://{h}" for h in allowed_hosts}:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            resp.headers["Vary"] = "Origin"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        return resp

    history = []

    def record(res, kind):
        a = res.get("analyst", {})
        history.append({"ts": a.get("timestamp", utcnow()).replace(" UTC", ""), "type": kind, "live": res.get("live_checked", False),
                        "target": (res.get("host") or res.get("input") or "")[:70], "score": res["risk_score"], "level": res["level"],
                        "classification": res["classification"], "ms": a.get("latency_ms", 0)})
        del history[:-200]

    pages = {"/": ("Home", HOME_BODY, HOME_JS), "/how-it-works": ("How it works", HOW_BODY, ""), "/analyst": ("Analyst dashboard", ANALYST_BODY, ANALYST_JS)}
    for path, (ttl, body, js) in pages.items():
        app.add_url_rule(path, endpoint="p" + (path.strip("/") or "home"),
                         view_func=(lambda t=ttl, p=path, bd=body, j=js: Response(site_page(t, p, bd, j), mimetype="text/html")))

    @app.get("/check")
    def index():
        return Response(DASHBOARD_HTML, mimetype="text/html")

    @app.get("/api/stats")
    def stats():
        lv = {}
        for h in history:
            lv[h["level"]] = lv.get(h["level"], 0) + 1
        return jsonify(total=len(history), by_level=lv, avg_ms=round(sum(h["ms"] for h in history) / len(history)) if history else 0,
                       recent=list(reversed(history[-25:])))

    @app.get("/api/health")
    def health():
        return jsonify(ok=True, version=VERSION, models_ready=STORE.ready,
                       strategy=(STORE.meta or {}).get("strategy", "-"))

    @app.get("/api/model")
    def model():
        if not STORE.ready:
            return jsonify(error="Models are not trained yet."), 503
        m = STORE.meta
        return jsonify({k: m[k] for k in ("metrics", "ablation", "top_features", "data_source", "synthetic", "n_samples",
                                          "n_train", "n_val", "n_test", "trained_at", "strategy")})

    @app.route("/api/analyze/url", methods=["POST", "OPTIONS"])
    def analyze_url():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        url, live = str(data.get("url", "")), bool(data.get("live", True))
        try:
            key = (normalize_url(url).lower(), live)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        now = time.time()
        with lock:
            hit = cache.get(key)
            if hit and now - hit[0] < 600:
                return jsonify(hit[1])
        try:
            res = assess_url(url, live=live, explain=True)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except RuntimeError as e:
            return jsonify(error=str(e)), 503
        except Exception as e:
            return jsonify(error=f"Analysis failed: {e.__class__.__name__}: {e}"), 500
        record(res, "url")
        with lock:
            if len(cache) > 3000:
                cache.clear()
            cache[key] = (now, res)
        return jsonify(res)

    @app.route("/api/analyze/email", methods=["POST", "OPTIONS"])
    def analyze_mail():
        if request.method == "OPTIONS":
            return ("", 204)
        data = request.get_json(silent=True) or {}
        try:
            res = analyze_email(str(data.get("raw", ""))[:400_000], live=bool(data.get("live", False)))
            record(res, "email")
            return jsonify(res)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        except RuntimeError as e:
            return jsonify(error=str(e)), 503
        except Exception as e:
            return jsonify(error=f"Analysis failed: {e.__class__.__name__}: {e}"), 500

    return app


def serve(port: int, open_browser: bool = True) -> None:
    import logging
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port))
    except OSError:
        print(f"[!] Port {port} is already in use. Close the other program or run:  python phishguard.py --port {port + 1}")
        print("    (then re-load the Chrome extension folder, it is regenerated for the new port)")
        sys.exit(1)
    finally:
        s.close()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    app = create_app(port)
    url = f"http://127.0.0.1:{port}/"
    print(f"\n  PhishGuard is running ->  {url}\n  Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(1.2, lambda: __import__("webbrowser").open(url)).start()
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False, use_reloader=False)


# --------------------------------------------------------------------------------------
# 12. Command line
# --------------------------------------------------------------------------------------
def print_report(r: dict) -> None:
    bar = "#" * (r["risk_score"] // 5) + "." * (20 - r["risk_score"] // 5)
    print(f"\n  {r['headline']}")
    print(f"  Risk score : {r['risk_score']}/100  [{bar}]  {r['level_label']}")
    print(f"  Result     : {r['classification']}")
    for f in r.get("flags", []):
        print(f"  ! {f}")
    if r.get("reasons"):
        print("\n  Why:")
        for x in r["reasons"][:8]:
            print(f"   - {x['text']}  [{x['source']}]")
    if r.get("good_signs"):
        print("\n  Reassuring:")
        for x in r["good_signs"]:
            print(f"   + {x}")
    if r.get("did_you_mean"):
        print(f"\n  Did you mean: {r['did_you_mean']} ?")
    print(f"\n  What to do : {r['recommendation']}\n")


def ensure_models(train_if_missing: bool = True) -> None:
    if STORE.load():
        return
    if not train_if_missing:
        print("Models are not trained yet. Run:  python phishguard.py train")
        sys.exit(1)
    print("No trained models found - training now (one-time, a few minutes).")
    train_models()
    if not STORE.load():
        print("Training failed.")
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(prog="phishguard.py", description="PhishGuard - CatBoost + XGBoost phishing detection")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--no-browser", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("train", help="download data and (re)train the models")
    t.add_argument("--per-class", type=int, default=15000)
    t.add_argument("--offline", action="store_true", help="use synthetic demo data (no downloads)")
    t.add_argument("--phish-file")
    t.add_argument("--legit-file")
    t.add_argument("--seed", type=int, default=42)
    sv = sub.add_parser("serve", help="start the dashboard and API")
    sv.add_argument("--port", type=int, default=None)
    c = sub.add_parser("check", help="check one URL from the terminal")
    c.add_argument("url")
    c.add_argument("--live", action="store_true")
    em = sub.add_parser("email", help="check an e-mail file (.eml or text)")
    em.add_argument("file")
    em.add_argument("--live", action="store_true")
    sub.add_parser("extension", help="(re)write the Chrome extension folder")
    a = ap.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    port = getattr(a, "port", None) or DEFAULT_PORT

    if a.cmd == "train":
        train_models(a.per_class, a.offline, a.phish_file, a.legit_file, a.seed)
    elif a.cmd == "check":
        ensure_models()
        print_report(assess_url(a.url, live=a.live))
    elif a.cmd == "email":
        ensure_models()
        print_report(analyze_email(Path(a.file).read_text(encoding="utf-8", errors="ignore"), live=a.live))
    elif a.cmd == "extension":
        print(f"Chrome extension written to: {write_extension(port)}")
    else:                                              # default: everything
        print(f"\n  {APP_NAME} {VERSION}  -  CatBoost + XGBoost + Explainable AI\n")
        ext = write_extension(port)
        ensure_models()
        print(f"  Chrome extension folder: {ext}\n  (chrome://extensions -> Developer mode -> Load unpacked)")
        serve(port, open_browser=not a.no_browser)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
