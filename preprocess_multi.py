# -*- coding: utf-8 -*-
"""Пере-биннинг TESS кривых на другое число фазовых бинов (256 / 1024) для теста дискретизационной инвариантности."""
import numpy as np, pandas as pd, time, sys
from pathlib import Path
from astropy.io import fits

ROOT = Path(__file__).parent
DATA = ROOT / "data"
BJD_OFFSET = 2457000.0

def build(n_bins):
    sel = pd.read_csv(DATA / "selection.csv")
    Xf, Xm, Ym = [], [], []
    t0 = time.time()
    for i, r in sel.iterrows():
        with fits.open(DATA / "fits" / r.fname) as hd:
            d = hd[1].data
            t = np.array(d["TIME"], np.float64); f = np.array(d["PDCSAP_FLUX"], np.float64)
            fe = np.array(d["PDCSAP_FLUX_ERR"], np.float64); q = np.array(d["QUALITY"], np.int32)
        m = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (fe > 0) & (q == 0)
        t, f, fe = t[m], f[m], fe[m]
        med = np.median(f); fn = f / med
        mad = max(1.4826 * np.median(np.abs(fn - 1.0)), 1e-5)
        keep = fn < 1.0 + 8.0 * mad
        t, fn = t[keep], fn[keep]
        P = float(r.pl_orbper); t0b = float(r.pl_tranmid)
        if t0b > 2400000: t0b -= BJD_OFFSET
        dur_d = float(r.pl_trandurh) / 24.0; half_ph = 0.5 * dur_d / P
        phase = ((t - t0b + 0.5 * P) % P) / P - 0.5
        idx = np.clip(np.floor((phase + 0.5) * n_bins).astype(np.int32), 0, n_bins - 1)
        cnt = np.bincount(idx, minlength=n_bins).astype(np.float64)
        s = np.bincount(idx, weights=fn - 1.0, minlength=n_bins)
        has = cnt > 0
        binned = np.zeros(n_bins); binned[has] = s[has] / cnt[has]
        valid = binned[has]
        sigma = max(1.4826 * np.median(np.abs(valid - np.median(valid))), 1e-6)
        phi = (np.arange(n_bins) + 0.5) / n_bins - 0.5
        tmask = (np.abs(phi) < half_ph).astype(np.float32)
        xf = np.zeros(n_bins, np.float32); xf[has] = np.clip(binned[has] / sigma, -80.0, 20.0)
        Xf.append(xf); Xm.append(has.astype(np.float32)); Ym.append(tmask)
        if (i + 1) % 200 == 0:
            print(n_bins, i + 1, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(DATA / f"dataset_bins{n_bins}.npz", X_flux=np.array(Xf), X_mask=np.array(Xm), Y_mask=np.array(Ym))
    print("saved bins", n_bins, len(Xf), round(time.time() - t0, 1))

if __name__ == "__main__":
    for nb in [int(x) for x in sys.argv[1:]] or [256, 1024]:
        build(nb)
