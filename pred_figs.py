# -*- coding: utf-8 -*-
"""Примеры предсказаний FNO/CNN на test и спектральные фильтры обученного FNO."""
import numpy as np, torch, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from run_tess import *
from models_tess import FNO1dTransit, CNN1dTransit

ROOT = Path(__file__).parent; FIGS = ROOT / "figs_tess"; FIGS.mkdir(exist_ok=True)
INK = "#16233B"; BLUE = "#2563EB"; TEAL = "#0D9488"; AMBER = "#D97706"; GRAY = "#64748B"; RED = "#DC2626"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
fno = FNO1dTransit(in_ch=4, width=48, modes=32, depth=4, aux_dim=ds["aux_dim"], local_k=9, residual=True, film=False).to(DEVICE)
fno.load_state_dict(torch.load(ROOT / "ckpt_FNO_k9.pt", map_location=DEVICE)); fno.eval()
cnn = CNN1dTransit(in_ch=4, aux_dim=ds["aux_dim"]).to(DEVICE)
cnn.load_state_dict(torch.load(ROOT / "ckpt_CNN.pt", map_location=DEVICE)); cnn.eval()

with torch.no_grad():
    X = ds["X"][te].to(DEVICE); mask = ds["mask"][te].to(DEVICE); aux = ds["aux"][te].to(DEVICE)
    cls_f, seq_f, _ = fno(X, mask, aux); p_f = torch.sigmoid(cls_f).cpu().numpy(); s_f = torch.sigmoid(seq_f).cpu().numpy()
    cls_c, seq_c, _ = cnn(X, mask, aux); p_c = torch.sigmoid(cls_c).cpu().numpy(); s_c = torch.sigmoid(seq_c).cpu().numpy()
y = d["y"][te]; ym = ds["ym"].numpy()[te]; xf = d["xf"][te]
print("FNO test AUC %.3f | CNN test AUC %.3f" % (clf_metrics(y, p_f)["auc"], clf_metrics(y, p_c)["auc"]))

# выбираем показательные примеры: 2 планеты (уверенно верно), 1 FP с вторичным затмением/верно, 1 ошибка
idx_planet = np.where(y == 1)[0]; idx_fp = np.where(y == 0)[0]
sel = []
sel.append(int(idx_planet[np.argsort(-p_f[idx_planet])[0]]))          # уверенная планета
sel.append(int(idx_planet[np.argsort(np.abs(p_f[idx_planet] - 0.5))[0]]))  # пограничная планета
sel.append(int(idx_fp[np.argsort(p_f[idx_fp])[0]]))                    # уверенный FP
fp_errors = idx_fp[p_f[idx_fp] > 0.5]
if len(fp_errors):
    sel.append(int(fp_errors[np.argmax(p_f[fp_errors])]))              # ложная тревога FNO
else:
    sel.append(int(idx_planet[np.argsort(p_f[idx_planet])[0]]))

phi = (np.arange(512) + 0.5) / 512 - 0.5
fig, axes = plt.subplots(2, 2, figsize=(14, 7.2))
for ax, i in zip(axes.ravel(), sel):
    ax.plot(phi, xf[i], color="#94A3B8", lw=0.8, alpha=0.8, label="вход (z-поток)")
    ax.fill_between(phi, -70, 25, where=ym[i] > 0, color=AMBER, alpha=0.18, lw=0, label="истинная маска")
    ax.plot(phi, 25 + 55 * s_f[i] - 70, color=BLUE, lw=1.8, label="FNO: маска транзита (масштаб)")
    ax.plot(phi, 25 + 55 * s_c[i] - 70, color=TEAL, lw=1.3, ls="--", label="CNN: маска транзита")
    ax.set_ylim(-35, 15); ax.set_xlim(-0.5, 0.5)
    ax.set_title(f"истина: {'планета' if y[i] == 1 else 'FP'} | p(FNO)={p_f[i]:.2f}, p(CNN)={p_c[i]:.2f}",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Фаза"); ax.set_ylabel("z-поток (σ)")
    ax.grid(alpha=0.2, lw=0.6); ax.set_axisbelow(True)
axes[0, 0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("Примеры выхода FNO: маска транзита по фазе и вероятность планеты (test)", fontsize=13, fontweight="bold")
fig.tight_layout(); fig.savefig(FIGS / "fig_pred_examples.png", dpi=150); plt.close(fig)

# ---------------- спектральные фильтры ----------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for k, blk in enumerate(fno.blocks):
    w1 = blk.spec.w1.detach().cpu().numpy(); w2 = blk.spec.w2.detach().cpu().numpy()
    e = (np.abs(w1) ** 2).mean(axis=(0, 1)) + (np.abs(w2) ** 2).mean(axis=(0, 1))
    e = e / e.sum()
    axes[0].plot(np.arange(len(e)), e, lw=2.0, label=f"FNO-блок {k+1}")
    axes[1].plot(np.arange(1, len(e) + 1), np.cumsum(e), lw=2.0, label=f"FNO-блок {k+1}")
axes[0].set_yscale("log"); axes[0].set_xlabel("Индекс моды Фурье k"); axes[0].set_ylabel("Доля энергии весов")
axes[0].set_title("Энергия обучаемых фильтров R по модам", fontweight="bold")
axes[1].set_xlabel("Число мод k (из 32)"); axes[1].set_ylabel("Кумулятивная доля энергии")
axes[1].set_title("Сколько мод нужно, чтобы набрать энергию фильтра", fontweight="bold")
for ax in axes:
    ax.grid(alpha=0.25, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9)
fig.suptitle("Спектральные фильтры FNO: энергия распределена по широкому диапазону мод (транзит — резкая локальная структура)", fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout(); fig.savefig(FIGS / "fig_spectral.png", dpi=150); plt.close(fig)
print("saved pred figs")

# ---------------- EDA: примеры планета/FP ----------------
fig, axes = plt.subplots(2, 4, figsize=(15, 7))
rng = np.random.RandomState(0)
planets = rng.choice(np.where(d["y"] == 1)[0], 4, replace=False); fps = rng.choice(np.where(d["y"] == 0)[0], 4, replace=False)
for row, ids in enumerate([planets, fps]):
    for ax, i in zip(axes[row], ids):
        ax.plot(phi, d["xf"][i], color="#334155", lw=0.7)
        ax.fill_between(phi, -70, 25, where=d["ym"][i] > 0, color=AMBER, alpha=0.25, lw=0)
        ax.set_ylim(-35, 15); ax.set_xlim(-0.5, 0.5)
        ax.set_title(f"{'планета' if d['y'][i] == 1 else 'FP'} | P={d['meta'].period[i]:.2f} д, dur={d['meta'].dur_h[i]:.1f} ч", fontsize=9)
        ax.set_xticks([-0.5, 0, 0.5]); ax.tick_params(labelsize=8)
fig.suptitle("Фазовые кривые: планеты (сверху) и ложные срабатывания (снизу); оранжевое — транзитное окно", fontsize=12.5, fontweight="bold")
fig.tight_layout(); fig.savefig(FIGS / "fig_eda_examples.png", dpi=150); plt.close(fig)
print("saved eda examples")
