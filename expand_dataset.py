# -*- coding: utf-8 -*-
"""Расширение выборки TESS TOI до N на класс (планеты vs FP) и докачка light curves."""
import sys, time, requests, pandas as pd, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).parent
DATA = ROOT / "data"
N_PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 450
THREADS = 10

toi = pd.read_csv(ROOT / "toi_catalog_raw.csv")
toi["cls"] = toi.tfopwg_disp.map({"CP": "planet", "KP": "planet", "FP": "fp"})
d = toi[toi.cls.notna()].copy()
for c in ["pl_orbper", "pl_tranmid", "pl_trandep", "pl_trandurh", "st_tmag", "st_teff", "st_rad", "st_logg"]:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=["pl_orbper", "pl_tranmid", "pl_trandep", "pl_trandurh"])
d = d[(d.pl_orbper > 0.3) & (d.pl_orbper < 30) & (d.pl_trandep > 0) & (d.pl_trandurh > 0)]
d = d.sort_values("toi").drop_duplicates("tid")
fl = pd.read_csv(DATA / "lc_index.csv")
idx = fl.sort_values("sector").groupby("tid").first().reset_index()[["tid", "sector", "exptime", "fname", "url"]]
m = d.merge(idx, on="tid", how="inner")

old = pd.read_csv(DATA / "selection.csv")
keep = old[["tid"]].copy(); keep["keep"] = True
m = m.merge(keep, on="tid", how="left")
sel_old = m[m.keep == True].copy()
rest = m[m.keep != True].copy()
parts = [sel_old]
for cls in ["planet", "fp"]:
    n_have = int((sel_old.cls == cls).sum()); need = max(0, N_PER_CLASS - n_have)
    pool = rest[rest.cls == cls]
    add = pool.sample(n=min(need, len(pool)), random_state=100 + (0 if cls == "planet" else 1))
    print(cls, "have", n_have, "need", need, "adding", len(add))
    parts.append(add)
sel = pd.concat(parts, ignore_index=True).drop(columns=["keep"]).sample(frac=1.0, random_state=7).reset_index(drop=True)
sel.to_csv(DATA / "selection.csv", index=False)
print("new selection:", sel.cls.value_counts().to_dict(), "total", len(sel))

def download(row):
    out = DATA / "fits" / row.fname
    if out.exists() and out.stat().st_size > 100_000:
        return "cached", 0
    for attempt in range(4):
        try:
            r = requests.get(row.url, timeout=180)
            if r.status_code == 200 and len(r.content) > 100_000 and r.content[:6] == b"SIMPLE":
                out.write_bytes(r.content); return "ok", len(r.content)
        except Exception:
            pass
        time.sleep(2 + 3 * attempt)
    return "fail", 0

t0 = time.time(); done = 0
with ThreadPoolExecutor(THREADS) as ex:
    futs = [ex.submit(download, row) for row in sel.itertuples(index=False)]
    for f in as_completed(futs):
        st, size = f.result(); done += 1
        if st == "fail" or done % 100 == 0:
            print(done, st, size, round(time.time() - t0, 1), flush=True)
print("files:", len(list((DATA / "fits").glob("*.fits"))), "elapsed", round(time.time() - t0, 1))
