#!/usr/bin/env bash
# Downloads every data source at the pinned version used in the manuscript and checks the SHA-256 hashes.
# Usage:  bash scripts/fetch_data.sh [EXT_DIR]      (default EXT_DIR=/tmp/ds)
set -euo pipefail
EXT="${1:-/tmp/ds}"; ROOT="$(cd "$(dirname "$0")/.." && pwd)"; CACHE="$ROOT/phishguard_data/cache"
R=https://raw.githubusercontent.com
mkdir -p "$CACHE" "$EXT/pdd/input" "$EXT/Using-machine-learning-to-detect-malicious-URLs/data" "$EXT/openphish"
get() { echo "-> $2"; curl -fsSL --retry 3 -o "$2" "$1"; }
get $R/mitchellkrogza/Phishing.Database/bd042bb/phishing-links-ACTIVE.txt "$CACHE/phishing-links-ACTIVE.txt"
get $R/opendns/public-domain-lists/master/opendns-top-domains.txt          "$CACHE/opendns-top-domains.txt"
get $R/ebubekirbbr/pdd/90b394d/input/data_legitimate_36400.json             "$EXT/pdd/input/data_legitimate_36400.json"
get $R/ebubekirbbr/pdd/90b394d/input/data_phishing_37175.json               "$EXT/pdd/input/data_phishing_37175.json"
get $R/faizann24/Using-machine-learning-to-detect-malicious-URLs/0102487/data/data.csv "$EXT/Using-machine-learning-to-detect-malicious-URLs/data/data.csv"
get $R/openphish/public_feed/b886b44/feed.txt                               "$EXT/openphish/feed.txt"
get $R/zakird/crux-top-lists/a67d0c8/data/global/current.csv.gz             "$EXT/crux.csv.gz"
# Time-stamped OpenPhish history: first day on which each URL appeared in the public feed (Oct. 2024 - Dec. 2026)
if [ ! -d "$EXT/openphish_git" ]; then git clone -q https://github.com/openphish/public_feed "$EXT/openphish_git"; fi
git -C "$EXT/openphish_git" checkout -q 4804ed99
git -C "$EXT/openphish_git" log --reverse -p --format="@@C %cI" -- feed.txt | python3 -c "
import sys, json
first, cur = {}, None
for line in sys.stdin:
    if line.startswith('@@C '): cur = line[4:14]; continue
    if line.startswith('+') and not line.startswith('+++'):
        u = line[1:].strip()
        if u.lower().startswith(('http://', 'https://')) and u not in first: first[u] = cur
json.dump(first, open('$EXT/openphish_first_seen.json', 'w'))
print(len(first), 'time-stamped OpenPhish URLs')"
echo "SHA-256 (first 12 hex digits) - expected: be4a179b3ac9, aba7a11689d0, 410165bb4a6b"
sha256sum "$CACHE/phishing-links-ACTIVE.txt" "$CACHE/opendns-top-domains.txt" "$EXT/crux.csv.gz" | cut -c1-12
