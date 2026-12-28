# -*- coding: utf-8 -*-
"""Рисунки для постера A1: демонстрационный пример и график устойчивости/инвариантности."""
import json, numpy as np, pandas as pd, torch
from pathlib import Path
from astropy.io import fits
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_tess import load_data, stratified_split, make_tensors, DEVICE
from models_tess import FNO1dTransit

ROOT = Path(__file__).parent
OUT = ROOT / "poster_figs"; OUT.mkdir(exist_ok=True)
INK = "#0d2b5c"; BLUE = "#1f6fe0"; TEAL = "#0e9f8e"; AMBER = "#f59e0b"; RED = "#e11d48"; GRAY = "#64748b"
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.facecolor": "white", "figure.facecolor": "white",
                     "axes.edgecolor": "#94a3b8", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": "#475569", "ytick.color": "#475569", "axes.spines.top": False, "axes.spines.right": False})

# ---------- 1. demo: сырая кривая + фолдинг с маской FNO ----------
d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
meta = d["meta"]
m = FNO1dTransit(in_ch=4, width=48, modes=32, depth=4, local_k=9, residual=True, film=False, aux_dim=ds["aux_dim"]).to(DEVICE)
m.load_state_dict(torch.load(ROOT / "ckpt_FNO_k9.pt", map_location=DEVICE)); m.eval()
with torch.no_grad():
    cls_te, seq_te, _ = m(ds["X"][te].to(DEVICE), ds["mask"][te].to(DEVICE), ds["aux"][te].to(DEVICE))
p_te = torch.sigmoid(cls_te).cpu().numpy(); y_te = d["y"][te]
depth_pct = -(d["xf"][te]).min(axis=1) * meta.sigma.values[te] * 100
# выбираем чистый «показательный» пример: планета из test, p>0.93, глубокий заметный транзит
cand = [k for k in range(len(te)) if y_te[k] == 1 and p_te[k] > 0.93 and depth_pct[k] > 0.8]
k = cand[int(np.argmax([depth_pct[c] for c in cand]))] if cand else int(np.argmax(p_te))
mi = int(te[k]); p_planet = float(p_te[k])
with torch.no_grad():
    cls, seq, _ = m(ds["X"][mi:mi + 1].to(DEVICE), ds["mask"][mi:mi + 1].to(DEVICE), ds["aux"][mi:mi + 1].to(DEVICE))
prob_mask = torch.sigmoid(seq)[0].cpu().numpy()
print("demo example:", meta.fname[mi], "TIC", meta.tid[mi], "p(planet)=", round(p_planet, 3), "P=", round(meta.period[mi], 3), "SNR=", round(meta.snr[mi], 1))

with fits.open(ROOT / "data" / "fits" / meta.fname[mi]) as hd:
    dd = hd[1].data
    t = np.array(dd["TIME"], float); f = np.array(dd["PDCSAP_FLUX"], float); q = np.array(dd["QUALITY"], int)
ok = np.isfinite(t) & np.isfinite(f) & (q == 0); t, f = t[ok], f[ok]; fn = f / np.median(f)
P = float(meta.period[mi]); t0 = float(meta.t0_bjd[mi]); dur = float(meta.dur_h[mi]) / 24.0
phase = ((t - t0 + 0.5 * P) % P) / P - 0.5
phi = (np.arange(512) + 0.5) / 512 - 0.5
sig = float(meta.sigma[mi]); flux_bin = d["xf"][mi] * sig
depth_min = float(np.min(1 + flux_bin))
ymin = min(0.99, depth_min - 0.0035); ymax = 1.0025

fig, axes = plt.subplots(2, 1, figsize=(9.0, 6.6), dpi=250, gridspec_kw=dict(height_ratios=[1.0, 1.08], hspace=0.52))
ax = axes[0]
tt = t[0] + ((t0 - t[0]) % P) + np.arange(-1, 30) * P; tt = tt[(tt > t[0]) & (tt < t[-1])]
for tc in tt:
    ax.axvspan(tc - t[0] - dur / 2, tc - t[0] + dur / 2, color=AMBER, alpha=0.35, lw=0)
ax.plot(t - t[0], fn, ".", ms=1.8, color="#334155", alpha=0.5, rasterized=True)
ax.set_xlim(0, t[-1] - t[0]); ax.set_ylim(ymin, ymax)
ax.set_xlabel("Время, дни", fontsize=17, labelpad=2); ax.set_ylabel("Норм. поток", fontsize=17, labelpad=2)
ax.tick_params(labelsize=13.5)
ax.set_title(f"Сырая кривая TESS · P = {P:.2f} дн · {len(tt)} транзитов", fontsize=18, fontweight="bold", color=INK, pad=9)

ax = axes[1]
ax.plot(phase, fn, ".", ms=1.6, color="#94a3b8", alpha=0.45, rasterized=True)
half = 0.5 * dur / P
ax.axvspan(-half, half, color=AMBER, alpha=0.30, lw=0, label="транзитное окно (цель)")
ax.plot(phi, 1 + flux_bin, color=BLUE, lw=2.2, label="512 фазовых бинов")
prob_offset = ymin + 0.015 * (ymax - ymin); prob_h = 0.23 * (ymax - ymin)
ax.fill_between(phi, prob_offset, prob_offset + prob_h * prob_mask, color=RED, alpha=0.32, lw=0)
ax.plot(phi, prob_offset + prob_h * prob_mask, color=RED, lw=2.4, label=f"маска транзита FNO · p(планета) = {p_planet:.2f}")
ax.set_xlim(-0.5, 0.5); ax.set_ylim(ymin, ymax)
ax.set_xlabel("Фаза φ  (0 — середина транзита)", fontsize=17, labelpad=2); ax.set_ylabel("Норм. поток", fontsize=17, labelpad=2)
ax.tick_params(labelsize=13.5)
ax.set_title("Фолдинг по фазе и предсказание FNO1d", fontsize=18, fontweight="bold", color=INK, pad=9)
ax.legend(fontsize=11.5, frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.92, loc="upper left")
fig.savefig(OUT / "poster_demo.png", dpi=250, bbox_inches="tight", pad_inches=0.06); plt.close(fig)

# ---------- 2. robustness + resolution ----------
rob9 = json.loads((ROOT / "robustness_k9.json").read_text(encoding="utf-8"))
rob = json.loads((ROOT / "robustness.json").read_text(encoding="utf-8"))
rr = json.loads((ROOT / "resolution_256.json").read_text(encoding="utf-8"))
rr9 = json.loads((ROOT / "resolution_k9.json").read_text(encoding="utf-8"))

fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.9), dpi=250, gridspec_kw=dict(wspace=0.34))
ax = axes[0]
gx = [float(k) * 100 for k in rob9["gaps"].keys()]; gy = list(rob9["gaps"].values())
cx = [float(k) * 100 for k in rob["gaps"]["CNN1d"].keys()]; cy = list(rob["gaps"]["CNN1d"].values())
ax.plot(gx, gy, "o-", color=BLUE, lw=3.0, ms=7, label="FNO1d (k=9)")
ax.plot(cx, cy, "s-", color=TEAL, lw=3.0, ms=7, label="CNN1d")
ax.set_xlabel("Пропущено фазовых бинов, %", fontsize=15.5); ax.set_ylabel("ROC-AUC на тесте", fontsize=15.5)
ax.tick_params(labelsize=13); ax.grid(alpha=0.25, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Устойчивость к пропускам", fontsize=16.5, fontweight="bold", color=INK, pad=8)
ax.legend(fontsize=12.5, frameon=False, loc="lower left")
ax.annotate("0.900", (60, gy[-1]), xytext=(-10, 14), textcoords="offset points", color=BLUE, fontsize=13.5, fontweight="bold", ha="right")
ax.annotate("0.842", (60, cy[-1]), xytext=(-10, 14), textcoords="offset points", color=TEAL, fontsize=13.5, fontweight="bold", ha="right")
ax.set_ylim(0.828, 0.94)

ax = axes[1]
Ls = [256, 512, 1024]
fa = [rr9["FNO_train256"][f"L{L}"]["ap"] for L in Ls]; ca = [rr["CNN_train256"][f"L{L}"]["ap"] for L in Ls]
ax.plot(Ls, fa, "o-", color=BLUE, lw=3.0, ms=7, label="FNO1d (k=9)")
ax.plot(Ls, ca, "s-", color=TEAL, lw=3.0, ms=7, label="CNN1d")
ax.set_xscale("log", base=2); ax.set_xticks(Ls); ax.set_xticklabels(["256", "512", "1024"])
ax.set_xlim(230, 1220); ax.set_ylim(0.535, 0.725)
ax.set_xlabel("Бинов при тесте (обучение — 256)", fontsize=15.5); ax.set_ylabel("Average Precision (AP)", fontsize=15.5)
ax.tick_params(labelsize=13); ax.grid(alpha=0.25, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Zero-shot перенос между сетками", fontsize=16.5, fontweight="bold", color=INK, pad=8)
ax.legend(fontsize=12.5, frameon=False, loc="lower left")
ax.annotate("0.668", (1024, fa[-1]), xytext=(-8, 10), textcoords="offset points", color=BLUE, fontsize=13.5, fontweight="bold", ha="right")
ax.annotate("0.551", (1024, ca[-1]), xytext=(-8, 9), textcoords="offset points", color=TEAL, fontsize=13.5, fontweight="bold", ha="right")
fig.savefig(OUT / "poster_robust.png", dpi=250, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
print("saved poster figs:", [p.name for p in OUT.glob("*.png")])
