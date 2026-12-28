# -*- coding: utf-8 -*-
"""Скачивание скриптов-индексов TESS SPOC light curves по секторам и матчинг с TOI каталогом."""
import re, time, requests, concurrent.futures as cf
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
CACHE = ROOT / "data" / "scripts"; CACHE.mkdir(parents=True, exist_ok=True)
SECTORS = list(range(1, 41))

def fetch(s):
    p = CACHE / f"sector_{s:03d}.sh"
    if p.exists() and p.stat().st_size > 100000:
        return s, "cached", p.stat().st_size
    url = f"https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{s}_lc.sh"
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=90)
            if r.status_code == 200 and len(r.content) > 100000:
                p.write_bytes(r.content)
                return s, "ok", len(r.content)
        except Exception as e:
            pass
        time.sleep(2 + attempt * 3)
    return s, "fail", 0

t0 = time.time()
with cf.ThreadPoolExecutor(6) as ex:
    for res in ex.map(fetch, SECTORS):
        print(res, flush=True)
print("fetch time", round(time.time() - t0, 1))

# parse scripts: lines like curl ... -o <fname> <url>
pat = re.compile(r"-o\s+(\S+)\s+(\S+)")
files = []  # (sector, tic, exptime, fname, url)
for s in SECTORS:
    p = CACHE / f"sector_{s:03d}.sh"
    if not p.exists() or p.stat().st_size < 100000:
        continue
    text = p.read_text(errors="ignore")
    for fname, url in pat.findall(text):
        m = re.search(r"-s(\d{4})-(\d{16})-(\d{4})-s_lc\.fits", fname)
        if not m:
            continue
        files.append((s, int(m.group(2)), int(m.group(3)), fname, url))
fl = pd.DataFrame(files, columns=["sector", "tid", "exptime", "fname", "url"])
fl.to_csv(ROOT / "data" / "lc_index.csv", index=False)
print("index rows", len(fl), "unique tics", fl.tid.nunique(), "sectors", sorted(fl.sector.unique()))

toi = pd.read_csv(ROOT / "toi_catalog_raw.csv")
toi = toi.drop_duplicates("tid")
print(toi.tfopwg_disp.value_counts())
for disp in ["CP", "KP", "PC", "FP"]:
    tics = set(toi.loc[toi.tfopwg_disp == disp, "tid"].astype("int64"))
    m = fl[fl.tid.isin(tics)]
    print(disp, "TICs", len(tics), "covered", m.tid.nunique(), "rows", len(m))
