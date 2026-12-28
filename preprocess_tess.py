# -*- coding: utf-8 -*-
"""Препроцессинг TESS light curves: очистка, нормировка, фолдинг по эфемеридам TOI, биннинг по фазе."""
import numpy as np, pandas as pd, json, time
from pathlib import Path
from astropy.io import fits

ROOT = Path(__file__).parent
DATA = ROOT / "data"
N_BINS = 512
BJD_OFFSET = 2457000.0

sel = pd.read_csv(DATA / "selection.csv")
print("selection:", sel.shape, sel.cls.value_counts().to_dict())

def load_lc(fname):
    with fits.open(DATA / "fits" / fname) as hdul:
        d = hdul[1].data
        t = np.array(d["TIME"], dtype=np.float64)
        f = np.array(d["PDCSAP_FLUX"], dtype=np.float64)
        fe = np.array(d["PDCSAP_FLUX_ERR"], dtype=np.float64)
        q = np.array(d["QUALITY"], dtype=np.int32)
    m = np.isfinite(t) & np.isfinite(f) & np.isfinite(fe) & (fe > 0) & (q == 0)
    return t[m], f[m], fe[m]

rows = []
X_flux, X_mask, Y_mask, aux_all = [], [], [], []
t0 = time.time()
for i, r in sel.iterrows():
    try:
        t, f, fe = load_lc(r.fname)
    except Exception as e:
        print("FAIL read", r.fname, e)
        continue
    if len(t) < 500:
        print("few points", r.fname, len(t))
        continue
    med = np.median(f)
    if not np.isfinite(med) or med <= 0:
        continue
    fn = f / med
    # remove strong upward outliers only (flares / cosmic rays)
    mad = 1.4826 * np.median(np.abs(fn - 1.0))
    mad = max(mad, 1e-5)
    keep = fn < 1.0 + 8.0 * mad
    t, fn, fe = t[keep], fn[keep], fe[keep] / med

    P = float(r.pl_orbper)
    t0b = float(r.pl_tranmid)
    if t0b > 2400000:
        t0b -= BJD_OFFSET
    dur_d = float(r.pl_trandurh) / 24.0
    half_ph = 0.5 * dur_d / P

    phase = ((t - t0b + 0.5 * P) % P) / P - 0.5
    idx = np.floor((phase + 0.5) * N_BINS).astype(np.int32)
    idx = np.clip(idx, 0, N_BINS - 1)
    cnt = np.bincount(idx, minlength=N_BINS).astype(np.float64)
    s = np.bincount(idx, weights=fn - 1.0, minlength=N_BINS)
    s2 = np.bincount(idx, weights=(fn - 1.0) ** 2, minlength=N_BINS)
    has = cnt > 0
    binned = np.zeros(N_BINS); binned[has] = s[has] / cnt[has]
    # noise estimate from binned out-of-transit points (robust)
    valid = binned[has]
    sigma = 1.4826 * np.median(np.abs(valid - np.median(valid)))
    sigma = max(sigma, 1e-6)

    phi_bins = (np.arange(N_BINS) + 0.5) / N_BINS - 0.5
    tmask = (np.abs(phi_bins) < half_ph).astype(np.float32)
    n_in = int((tmask > 0).sum()); n_in_has = int(((tmask > 0) & has).sum())

    # stats: observed depth (ppm), snr
    out_vals = binned[has & (tmask == 0)]
    in_vals = binned[has & (tmask > 0)]
    depth_obs = (np.median(out_vals) - np.median(in_vals)) if len(in_vals) else np.nan
    snr = depth_obs / (sigma / np.sqrt(max(1, len(in_vals)))) if len(in_vals) else np.nan
    # observed transit window (for diagnostics): min bin near phase 0
    near = np.abs(phi_bins) < max(2 * half_ph, 0.03)
    dip_bin_phase = phi_bins[has & near][np.argmin(binned[has & near])] if (has & near).any() else np.nan

    x_flux = np.zeros(N_BINS, np.float32)
    x_flux[has] = np.clip(binned[has] / sigma, -80.0, 20.0)
    X_flux.append(x_flux)
    X_mask.append(has.astype(np.float32))
    Y_mask.append(tmask)
    aux_all.append([np.log10(P), float(r.pl_trandurh), dur_d / P, float(r.st_teff), float(r.st_logg),
                    float(r.st_rad), float(r.st_tmag)])
    rows.append(dict(tid=int(r.tid), toi=str(r.toi), dispos=r.tfopwg_disp, label=int(r.cls == "planet"),
                     sector=int(r.sector), fname=r.fname, period=P, t0_bjd=t0b, dur_h=float(r.pl_trandurh),
                     depth_ppm=float(r.pl_trandep), tmag=float(r.st_tmag), n_pts=len(t), sigma=sigma,
                     depth_obs_ppm=float(depth_obs * 1e6), snr=float(snr), n_in_bins=n_in, n_in_has=n_in_has,
                     n_has_bins=int(has.sum()), dip_bin_phase=float(dip_bin_phase), coverage=float(has.mean())))
    if (i + 1) % 100 == 0:
        print(i + 1, round(time.time() - t0, 1), "s", flush=True)

meta = pd.DataFrame(rows)
aux_names = ["logP", "dur_h", "duty", "teff", "logg", "rad", "tmag"]
aux = np.array(aux_all, np.float32)
np.savez_compressed(DATA / "dataset_raw.npz", X_flux=np.array(X_flux), X_mask=np.array(X_mask),
                    Y_mask=np.array(Y_mask), aux=aux, aux_names=np.array(aux_names))
meta.to_csv(DATA / "dataset_meta.csv", index=False)
print("saved", len(meta), "rows; bad reads:", len(sel) - len(meta))
print(meta.groupby("label")[["snr", "depth_obs_ppm", "sigma", "coverage", "n_in_has", "dip_bin_phase"]].describe().T.to_string())
print("detected dip SNR>5:", meta.assign(det=meta.snr > 5).groupby("label").det.mean().to_dict())
