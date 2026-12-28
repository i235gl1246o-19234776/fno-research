# -*- coding: utf-8 -*-
"""Иллюстрации для ноутбука: фолдинг кривой блеска и схема архитектуры."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
from astropy.io import fits

ROOT = Path(__file__).parent
FIGS = ROOT / "figs_tess"; FIGS.mkdir(exist_ok=True)
DATA = ROOT / "data"
INK = "#16233B"; BLUE = "#2563EB"; TEAL = "#0D9488"; AMBER = "#D97706"; GRAY = "#64748B"; RED = "#DC2626"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})

meta = pd.read_csv(DATA / "dataset_meta.csv"); sel = pd.read_csv(DATA / "selection.csv")
m = meta[(meta.label == 1) & (meta.snr > 20) & (meta.period < 6)].sort_values("snr", ascending=False).iloc[0]
row = sel.iloc[m.name]
print("example:", row.fname, row.tid, "P=", m.period, "dur=", m.dur_h, "snr=", m.snr)

with fits.open(DATA / "fits" / row.fname) as hd:
    d = hd[1].data
    t = np.array(d["TIME"], float); f = np.array(d["PDCSAP_FLUX"], float); q = np.array(d["QUALITY"], int)
ok = np.isfinite(t) & np.isfinite(f) & (q == 0)
t, f = t[ok], f[ok]; fn = f / np.median(f)

P = float(m.period); t0 = float(m.t0_bjd); dur = float(m.dur_h) / 24.0
phase = ((t - t0 + 0.5 * P) % P) / P - 0.5

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
ax = axes[0]
ax.plot(t - t[0], fn, ".", ms=1.2, color="#334155", alpha=0.6)
tt = t[0] + ((t0 - t[0]) % P) + np.arange(-1, 20) * P
tt = tt[(tt > t[0]) & (tt < t[-1])]
for k, tc in enumerate(tt):
    ax.axvspan(tc - t[0] - dur / 2, tc - t[0] + dur / 2, color=AMBER, alpha=0.25, lw=0)
ax.set_xlabel("Время, дни"); ax.set_ylabel("Нормированный поток")
ax.set_title(f"Сырая кривая блеска TESS ({m.fname.split('-s')[1][:4]}), P={P:.2f} дн", fontsize=12, fontweight="bold")
ax.set_ylim(1 - 6 * max(0.6 * m.depth_obs_ppm / 1e6, 0.003), 1.004)

ax = axes[1]
ax.plot(phase, fn, ".", ms=1.2, color="#94A3B8", alpha=0.35)
phi = (np.arange(512) + 0.5) / 512 - 0.5
sig = float(m.sigma)
ax.plot(phi, 1 + d["X_flux"][m.name] * sig if False else 1 + np.clip(np.load(DATA / "dataset_raw.npz")["X_flux"][m.name], -80, 20) * sig,
        color=BLUE, lw=1.3, label="512 фазовых бинов")
half = 0.5 * dur / P
ax.axvspan(-half, half, color=AMBER, alpha=0.2, lw=0, label="транзитное окно (цель sequence-головы)")
ax.set_xlabel("Фаза (0 — середина транзита)"); ax.set_ylabel("Нормированный поток")
ax.set_title("Фолдинг по эфемеридам TOI: транзит всегда в фазе 0", fontsize=12, fontweight="bold")
ax.legend(fontsize=9, frameon=False, loc="lower right")
ax.set_ylim(1 - 6 * max(0.6 * m.depth_obs_ppm / 1e6, 0.003), 1.004)
fig.tight_layout(); fig.savefig(FIGS / "fig_folding.png", dpi=150); plt.close(fig)

# ---------------- архитектура ----------------
def box(ax, x, y, w, h, text, fc="#EEF2F7", ec=BLUE, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.03", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.3)

def arrow(ax, x1, y1, x2, y2, c=GRAY):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15, color=c, lw=1.8, shrinkA=2, shrinkB=2))

fig, ax = plt.subplots(figsize=(13.2, 5.2))
ax.set_xlim(0, 13.2); ax.set_ylim(0, 5.2); ax.axis("off")
box(ax, 0.05, 2.2, 1.65, 1.25, "Вход:\nпоток (512)\n+ маска\n+ sin/cos фазы", fc="#E8F0FE", fs=9.5)
arrow(ax, 1.72, 2.82, 2.0, 2.82)
box(ax, 2.02, 2.55, 0.95, 0.55, "Lift\n1×1 conv", fc="white", ec=TEAL, fs=9.5)
arrow(ax, 2.99, 2.82, 3.25, 2.82)
box(ax, 3.27, 1.75, 4.35, 2.15,
    "FNO-блок × 4 (width 48, modes 32)\n\nFFT → R (низкие моды) → IFFT\n+ локальная ветка conv k=5\n+ residual → GroupNorm → GELU\n\nглобальная свёртка O(L log L)\n+ локальный контекст",
    fc="#FFF7E6", ec=AMBER, fs=10)
arrow(ax, 7.64, 2.82, 7.93, 2.82)
arrow(ax, 7.93, 2.82, 7.95, 4.05, c=GRAY); arrow(ax, 7.93, 2.82, 7.95, 2.42, c=GRAY)
# heads
box(ax, 7.97, 3.45, 2.35, 1.2, "Sequence-голова\n1×1 conv → маска\nтранзита по фазам", fc="#E8F0FE", ec=BLUE, fs=9.5)
box(ax, 7.97, 1.7, 2.35, 1.45, "Scalar-голова\navg + attention + max\npooling; aux-башня\n(period, dur, Teff, …)", fc="#E8F0FE", ec=BLUE, fs=9.5)

box(ax, 10.65, 3.45, 2.45, 1.2, "M_hat(φ): soft-маска\n(BCE+Dice, dense\nсупервизия)", fc="white", ec=TEAL, fs=9.5)
box(ax, 10.65, 1.7, 2.45, 1.45, "p(планета) = σ(logit_seq\n+ logit_aux) + регрессия\ngлубины и длительности", fc="white", ec=TEAL, fs=9.5)
arrow(ax, 10.33, 4.05, 10.63, 4.05); arrow(ax, 10.33, 2.42, 10.63, 2.42)
box(ax, 7.45, 0.35, 5.65, 0.8, "Aux-признаки (10): logP, duration, duty cycle, Teff, logg, R*, Tmag, missing-флаги",
    fc="#F1F5F9", ec=GRAY, fs=9.2)
arrow(ax, 10.3, 1.16, 9.6, 1.68, c=GRAY)
ax.text(6.6, 4.75, "FNO1d для верификации транзитов TESS: оператор «кривая блеска → маска транзита + вероятность планеты»",
        ha="center", fontsize=13, fontweight="bold", color=INK)
fig.tight_layout(); fig.savefig(FIGS / "fig_arch_tess.png", dpi=150); plt.close(fig)
print("saved figures")
