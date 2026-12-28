# -*- coding: utf-8 -*-
"""Отбор TESS TOI (планеты CP/KP vs ложные срабатывания FP) и скачивание 2-min SPOC light curves."""
import time, random, sys, requests, pandas as pd, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).parent
DATA = ROOT / "data"; (DATA / "fits").mkdir(parents=True, exist_ok=True)
N_PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
SEED = 42

toi = pd.read_csv(ROOT / "toi_catalog_raw.csv")
toi["cls"] = toi.tfopwg_disp.map({"CP": "planet", "KP": "planet", "FP": "fp"})
d = toi[toi.cls.notna()].copy()
num = ["pl_orbper", "pl_tranmid", "pl_trandep", "pl_trandurh", "st_tmag", "st_teff", "st_rad", "st_logg"]
for c in num:
    d[c] = pd.to_numeric(d[c], errors="coerce")
d = d.dropna(subset=["pl_orbper", "pl_tranmid", "pl_trandep", "pl_trandurh"])
d = d[(d.pl_orbper > 0.3) & (d.pl_orbper < 30) & (d.pl_trandep > 0) & (d.pl_trandurh > 0)]
d = d.sort_values("toi").drop_duplicates("tid")  # один TOI на звезду

fl = pd.read_csv(DATA / "lc_index.csv")
# один сектор на TIC: самый ранний доступный
idx = fl.sort_values(["sector"]).groupby("tid").first().reset_index()[["tid", "sector", "exptime", "fname", "url"]]
m = d.merge(idx, on="tid", how="inner")
print("covered:", m.cls.value_counts().to_dict())

rng = np.random.RandomState(SEED)
parts = []
for cls, n in [("planet", N_PER_CLASS), ("fp", N_PER_CLASS)]:
    sub = m[m.cls == cls].sample(n=min(n, (m.cls == cls).sum()), random_state=SEED)
    parts.append(sub)
sel = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
sel.to_csv(DATA / "selection.csv", index=False)
print("selected:", sel.cls.value_counts().to_dict(), "sectors:", sel.sector.nunique())

def download(row):
    out = DATA / "fits" / row.fname
    if out.exists() and out.stat().st_size > 100_000:
        return row.fname, "cached", out.stat().st_size
    for attempt in range(4):
        try:
            r = requests.get(row.url, timeout=180, stream=True)
            if r.status_code == 200:
                content = r.content
                if len(content) > 100_000 and content[:6] == b"SIMPLE":
                    out.write_bytes(content)
                    return row.fname, "ok", len(content)
        except Exception:
            pass
        time.sleep(2 + 3 * attempt)
    return row.fname, "fail", 0

t0 = time.time()
done = 0
with ThreadPoolExecutor(THREADS) as ex:
    futs = [ex.submit(download, row) for row in sel.itertuples(index=False)]
    for f in as_completed(futs):
        fname, status, size = f.result()
        done += 1
        if status == "fail" or done % 50 == 0:
            print(f"{done}/{len(sel)} {status} {fname} {size} [{time.time()-t0:.0f}s]", flush=True)
ok = sum(1 for f in (DATA / "fits").glob("*.fits"))
print("files in fits/:", ok, "elapsed", round(time.time() - t0, 1))
