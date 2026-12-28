# -*- coding: utf-8 -*-
"""Иллюстрации для презентации и отчёта о Fourier Neural Operator."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).parent / "figs"
OUT.mkdir(exist_ok=True)

INK = "#16233B"
BLUE = "#2563EB"
TEAL = "#0D9488"
AMBER = "#F59E0B"
RED = "#DC2626"
GRAY = "#64748B"
LIGHT = "#EEF2F7"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print("saved", name)


def box(ax, x, y, w, h, text, fc=LIGHT, ec=BLUE, fs=12, tc=INK, bold=True, r=0.02):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.008,rounding_size={r}",
                       fc=fc, ec=ec, lw=1.6, mutation_aspect=1)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=GRAY, lw=2.0, style="-|>"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=18,
                        color=color, lw=lw, shrinkA=2, shrinkB=2)
    ax.add_patch(a)


# ---------------------------------------------------------------- архитектура
fig, ax = plt.subplots(figsize=(11.6, 3.0))
ax.set_xlim(0, 11.6); ax.set_ylim(0, 3.0); ax.axis("off")
box(ax, 0.05, 0.95, 1.7, 1.1, "Вход a(x)\nфункция-\nпараметр", fc="#E8F0FE", ec=BLUE, fs=10.5)
arrow(ax, 1.83, 1.5, 2.1, 1.5)
box(ax, 2.15, 0.95, 1.3, 1.1, "P\nlifting\na → v₀", fc="white", ec=TEAL, fs=11)
arrow(ax, 3.53, 1.5, 3.8, 1.5)
for i in range(4):
    x = 3.85 + i * 1.66
    box(ax, x, 0.95, 1.5, 1.1, f"Fourier\nслой {i+1}", fc="#E8F0FE", ec=BLUE, fs=12)
    if i < 3:
        arrow(ax, x + 1.58, 1.5, x + 1.66, 1.5)
arrow(ax, 10.47, 1.5, 10.78, 1.5)
box(ax, 10.83, 0.95, 0.72, 1.1, "Q\nproj.", fc="white", ec=TEAL, fs=11)
ax.text(5.8, 2.55, "v₀ = P(a)   →   vₜ₊₁ = σ(Wvₜ + K·vₜ),  t = 0…3   →   u = Q(v₄)",
        ha="center", fontsize=13, color=INK, fontweight="bold")
ax.text(5.8, 0.35, "Один набор весов для любой сетки: параметры живут в пространстве Фурье, а не на узлах сетки",
        ha="center", fontsize=11, color=GRAY)
save(fig, "fig_arch.png")

# ---------------------------------------------------------------- Fourier-слой
fig, ax = plt.subplots(figsize=(12.0, 4.3))
ax.set_xlim(0, 12.4); ax.set_ylim(0, 4.3); ax.axis("off")
box(ax, 0.05, 1.7, 1.0, 0.9, "vₜ(x)", fc="#E8F0FE", ec=BLUE, fs=13)
# верхняя ветка
arrow(ax, 1.1, 2.35, 1.75, 3.25)
box(ax, 1.8, 2.85, 1.5, 0.85, "FFT\nℱ", fc="white", ec=BLUE, fs=12)
arrow(ax, 3.38, 3.27, 3.85, 3.27)
box(ax, 3.9, 2.7, 3.3, 1.15, "R — обучаемый комплексный\nтензор на низких модах\n(k ≤ k_max), высокие = 0",
    fc="#FFF7E6", ec=AMBER, fs=11)
arrow(ax, 7.28, 3.27, 7.75, 3.27)
box(ax, 7.8, 2.85, 1.5, 0.85, "IFFT\nℱ⁻¹", fc="white", ec=BLUE, fs=12)
arrow(ax, 9.38, 3.27, 9.95, 2.45)
# нижняя ветка
arrow(ax, 1.1, 1.95, 1.75, 1.15)
box(ax, 1.8, 0.7, 4.1, 0.85, "W — локальный линейный слой\n(точечный, как 1×1 свёртка)", fc="white", ec=TEAL, fs=10.5)
arrow(ax, 5.98, 1.12, 9.95, 1.95)
# сумма и активация
box(ax, 9.95, 1.7, 0.55, 0.9, "+", fc=LIGHT, ec=GRAY, fs=18)
box(ax, 9.9, 0.35, 1.1, 0.7, "σ\nReLU/GELU", fc="#E8F0FE", ec=BLUE, fs=10)
arrow(ax, 10.22, 1.68, 10.42, 1.1)
arrow(ax, 11.05, 0.7, 11.4, 0.7)
ax.text(11.9, 0.7, "vₜ₊₁(x)", ha="center", va="center", fontsize=13, fontweight="bold", color=INK)
ax.text(5.5, 4.05, "Fourier-слой: глобальная свёртка через спектр  +  локальная ветка",
        ha="center", fontsize=13, fontweight="bold")
ax.text(5.5, 0.02, "Глобальная ветка связывает все точки области за один слой; W сохраняет границы и высокие частоты",
        ha="center", fontsize=10.5, color=GRAY)
save(fig, "fig_layer.png")

# ---------------------------------------------------------------- моды / спектр
rng = np.random.default_rng(7)
n = 128
k = np.fft.fftfreq(n) * n
K1, K2 = np.meshgrid(k, k, indexing="ij")
spec = np.zeros((n, n), dtype=complex)
amp = np.exp(-np.sqrt(K1**2 + K2**2) / 9.0)
spec = amp * np.exp(2j * np.pi * rng.random((n, n)))
spec[0, 0] = 0
field = np.fft.ifft2(spec).real
field = (field - field.mean()) / field.std()

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7))
axes[0].imshow(field, cmap="RdBu_r", origin="lower")
axes[0].set_title("Поле v(x), 128×128", fontsize=11.5)
axes[0].set_xticks([]); axes[0].set_yticks([])
mag = np.abs(np.fft.fftshift(np.fft.fft2(field)))
axes[1].imshow(np.log10(mag + 1e-8), cmap="magma", origin="lower")
axes[1].set_title("Спектр |ℱv| (log)", fontsize=11.5)
axes[1].set_xticks([]); axes[1].set_yticks([])
kmax = 12
mask = np.zeros((n, n))
mask[:kmax, :kmax] = 1; mask[:kmax, -kmax:] = 1
mask[-kmax:, :kmax] = 1; mask[-kmax:, -kmax:] = 1
axes[2].imshow(mask, cmap="Blues", origin="lower", vmin=0, vmax=1.4)
axes[2].set_title("Маска R: k_max=12\n(«углы» FFT-тензора)", fontsize=11.5)
axes[2].set_xticks([]); axes[2].set_yticks([])
fig.suptitle("Усечение спектра: обучаемых параметров мало, но активации между слоями восстанавливают высокие частоты",
             fontsize=12.5, fontweight="bold", y=1.04)
save(fig, "fig_modes.png")

# ---------------------------------------------------------------- бенчмарки Burgers/Darcy
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
b_names = ["NN", "GCN", "FCN", "PCANN", "GNO", "MGNO", "LNO", "FNO"]
b_vals = [0.4452, 0.4198, 0.3238, 0.0393, 0.0699, 0.0364, 0.0189, 0.0139]
d_names = ["NN", "FCN", "PCANN", "RBM", "GNO", "MGNO", "FNO"]
d_vals = [0.1716, 0.1097, 0.0299, 0.0259, 0.0369, 0.0420, 0.0098]
for ax, names, vals, ttl in [
    (axes[0], b_names, b_vals, "Burgers 1D (s=8192), отн. L2-ошибка"),
    (axes[1], d_names, d_vals, "Darcy Flow 2D (s=421), отн. L2-ошибка"),
]:
    colors = [BLUE if nm == "FNO" else "#B9C4D4" for nm in names]
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=colors, height=0.62)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=11)
    ax.set_xscale("log")
    ax.set_xlim(0.005, 1.0)
    for yi, v in zip(y, vals):
        ax.text(v * 1.12, yi, f"{v:.4f}", va="center", fontsize=9.5,
                color=BLUE if v == min(vals) else GRAY,
                fontweight="bold" if v == min(vals) else "normal")
    ax.set_title(ttl, fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
fig.suptitle("FNO точнее всех базовых методов при фиксированном разрешении (данные: Li et al., 2021, табл. 3–4)",
             fontsize=12.5, fontweight="bold", y=1.03)
save(fig, "fig_bench.png")

# ---------------------------------------------------------------- Navier-Stokes
fig, ax = plt.subplots(figsize=(10.6, 4.3))
groups = ["ν=1e-3, T=50\nN=1000", "ν=1e-4, T=30\nN=10000", "ν=1e-5, T=20\nN=1000 (хаос)"]
data = {
    "FNO-3D": [0.0086, 0.0820, 0.1893],
    "FNO-2D": [0.0128, 0.0834, 0.1556],
    "U-Net":  [0.0245, 0.1190, 0.1982],
    "TF-Net": [0.0225, 0.1168, 0.2268],
    "ResNet": [0.0701, 0.2311, 0.2753],
}
cols = {"FNO-3D": BLUE, "FNO-2D": TEAL, "U-Net": "#B9C4D4", "TF-Net": "#94A3B8", "ResNet": "#CBD5E1"}
x = np.arange(3); w = 0.16
for i, (nm, vals) in enumerate(data.items()):
    ax.bar(x + (i - 2) * w, vals, w, label=nm, color=cols[nm])
ax.set_xticks(x); ax.set_xticklabels(groups, fontsize=11)
ax.set_ylabel("Относительная L2-ошибка")
ax.set_title("Navier–Stokes 2D (завихренность), сетка 64×64: FNO против CNN-базлайнов (табл. 1 статьи)",
             fontsize=12.5, fontweight="bold")
ax.legend(ncol=5, fontsize=10, frameon=False, loc="upper left")
ax.grid(axis="y", alpha=0.25, lw=0.6); ax.set_axisbelow(True)
ax.set_ylim(0, 0.31)
save(fig, "fig_ns.png")

# ---------------------------------------------------------------- ошибка vs разрешение
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
s_b = [256, 512, 1024, 2048, 4096, 8192]
fno_b = [0.0149, 0.0158, 0.0160, 0.0146, 0.0142, 0.0139]
fcn_b = [0.0958, 0.1407, 0.1877, 0.2313, 0.2855, 0.3238]
pc_b = [0.0398, 0.0395, 0.0391, 0.0383, 0.0392, 0.0393]
axes[0].plot(s_b, fno_b, "o-", color=BLUE, lw=2.4, ms=6, label="FNO")
axes[0].plot(s_b, fcn_b, "s--", color=RED, lw=1.8, ms=5, label="FCN (свёрточная сеть)")
axes[0].plot(s_b, pc_b, "^:", color=GRAY, lw=1.6, ms=5, label="PCANN (PCA+NN)")
axes[0].set_xscale("log", base=2); axes[0].set_yscale("log")
axes[0].set_xlabel("Разрешение сетки s"); axes[0].set_ylabel("Отн. L2-ошибка")
axes[0].set_title("Burgers: ошибка FNO не зависит от сетки", fontsize=12, fontweight="bold")
axes[0].legend(fontsize=10, frameon=False)
axes[0].grid(alpha=0.25, lw=0.6); axes[0].set_axisbelow(True)
s_d = [85, 141, 211, 421]
fno_d = [0.0108, 0.0109, 0.0109, 0.0098]
fcn_d = [0.0253, 0.0493, 0.0727, 0.1097]
pc_d = [0.0299, 0.0298, 0.0298, 0.0299]
axes[1].plot(s_d, fno_d, "o-", color=BLUE, lw=2.4, ms=6, label="FNO")
axes[1].plot(s_d, fcn_d, "s--", color=RED, lw=1.8, ms=5, label="FCN")
axes[1].plot(s_d, pc_d, "^:", color=GRAY, lw=1.6, ms=5, label="PCANN")
axes[1].set_xscale("log"); axes[1].set_yscale("log")
axes[1].set_xlabel("Разрешение сетки s"); axes[1].set_ylabel("Отн. L2-ошибка")
axes[1].set_title("Darcy Flow: та же картина", fontsize=12, fontweight="bold")
axes[1].legend(fontsize=10, frameon=False)
axes[1].grid(alpha=0.25, lw=0.6); axes[1].set_axisbelow(True)
fig.suptitle("Инвариантность к дискретизации — ключевое отличие оператора от конечномерной сети",
             fontsize=12.5, fontweight="bold", y=1.03)
save(fig, "fig_resolution.png")

# ---------------------------------------------------------------- скорость
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
ax = axes[0]
vals = [0.005, 2.2]
bars = ax.bar(["FNO\n(инференс)", "Псевдоспектральный\nсолвер"], vals, color=[BLUE, "#B9C4D4"], width=0.5)
ax.set_yscale("log"); ax.set_ylim(0.001, 10)
ax.set_ylabel("Время, с (лог. шкала)")
ax.set_title("Один прогон Navier–Stokes, 256×256", fontsize=12, fontweight="bold")
for b, v, lbl in zip(bars, vals, ["0.005 с", "2.2 с"]):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.25, lbl, ha="center", fontsize=12, fontweight="bold")
ax.text(0.5, 0.55, "×440 быстрее", transform=ax.transAxes, ha="center",
        fontsize=14, color=TEAL, fontweight="bold")
ax.grid(axis="y", alpha=0.25, lw=0.6); ax.set_axisbelow(True)
ax = axes[1]
vals = [150, 18 * 3600]
bars = ax.bar(["FNO-суррогат\nв MCMC", "Солвер\nв MCMC"], vals, color=[BLUE, "#B9C4D4"], width=0.5)
ax.set_yscale("log"); ax.set_ylim(10, 1e6)
ax.set_ylabel("Время, с (лог. шкала)")
ax.set_title("Байесовская обратная задача: 30 000 прогонов", fontsize=12, fontweight="bold")
for b, v, lbl in zip(bars, vals, ["2.5 минуты", "18 часов"]):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.3, lbl, ha="center", fontsize=12, fontweight="bold")
ax.text(0.5, 0.55, "×430 быстрее", transform=ax.transAxes, ha="center",
        fontsize=14, color=TEAL, fontweight="bold")
ax.grid(axis="y", alpha=0.25, lw=0.6); ax.set_axisbelow(True)
fig.suptitle("Скорость инференса: до 3 порядков относительно классических солверов (Li et al., 2021, §5.5)",
             fontsize=12.5, fontweight="bold", y=1.03)
save(fig, "fig_speed.png")

# ---------------------------------------------------------------- zero-shot super-resolution
rng = np.random.default_rng(3)
def field_from_modes(n, kmax=10):
    spec = np.zeros((n, n), dtype=complex)
    for k1 in range(-kmax, kmax + 1):
        for k2 in range(-kmax, kmax + 1):
            if k1 == 0 and k2 == 0:
                continue
            r = np.sqrt(k1**2 + k2**2)
            if r > kmax:
                continue
            a = rng.normal() / (1 + r) ** 1.6
            ph = rng.uniform(0, 2 * np.pi)
            spec[k1 % n, k2 % n] += a * np.exp(1j * ph)
    # сопряжённая симметрия для вещественного поля
    f = np.fft.ifft2(spec).real
    return (f - f.mean()) / (f.std() + 1e-9)

# одно и то же поле на двух сетках: строим спектр на 64, затем zero-pad до 256
n1, n2 = 64, 256
spec = np.zeros((n1, n1), dtype=complex)
for k1 in range(-10, 11):
    for k2 in range(-10, 11):
        if k1 == 0 and k2 == 0:
            continue
        r = np.hypot(k1, k2)
        if r > 10:
            continue
        spec[k1 % n1, k2 % n1] = (rng.normal() + 1j * rng.normal()) / (1 + r) ** 1.7
f1 = np.fft.ifft2(spec).real
big = np.zeros((n2, n2), dtype=complex)
km = 10
big[:km + 1, :km + 1] = spec[:km + 1, :km + 1]
big[:km + 1, -km:] = spec[:km + 1, -km:]
big[-km:, :km + 1] = spec[-km:, :km + 1]
big[-km:, -km:] = spec[-km:, -km:]
f2 = np.fft.ifft2(big).real * (n2 / n1) ** 2
scale = f1.std()
f1 = f1 / scale
f2 = f2 / scale

fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.6), gridspec_kw={"width_ratios": [1, 0.45, 1]})
vmin, vmax = -3, 3
axes[0].imshow(f1, cmap="RdBu_r", origin="lower", vmin=vmin, vmax=vmax)
axes[0].set_title("Обучение: сетка 64×64", fontsize=12, fontweight="bold")
axes[0].set_xticks([]); axes[0].set_yticks([])
axes[1].axis("off")
axes[1].annotate("", xy=(0.95, 0.5), xytext=(0.05, 0.5),
                 arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=3))
axes[1].text(0.5, 0.72, "те же веса", ha="center", fontsize=11.5, color=TEAL, fontweight="bold")
axes[1].text(0.5, 0.28, "без дообучения", ha="center", fontsize=11.5, color=TEAL, fontweight="bold")
axes[2].imshow(f2, cmap="RdBu_r", origin="lower", vmin=vmin, vmax=vmax)
axes[2].set_title("Инференс: сетка 256×256", fontsize=12, fontweight="bold")
axes[2].set_xticks([]); axes[2].set_yticks([])
fig.suptitle("Zero-shot super-resolution: одно поле, заданное спектром, вычисляется на любой сетке\n(в статье: Navier–Stokes 64×64×20 → 256×256×80, пространство и время)",
             fontsize=12.5, fontweight="bold", y=1.06)
save(fig, "fig_superres.png")

# ---------------------------------------------------------------- формулы (mathtext)
EQS = {
    "eq_operator": r"$G^{\dagger}:\ \mathcal{A}\rightarrow\mathcal{U},\qquad u = G_{\theta}(a)\ \approx\ G^{\dagger}(a)$",
    "eq_update": r"$v_{t+1}(x)\ :=\ \sigma\left(W\,v_t(x)\ +\ (\mathcal{K}\,v_t)(x)\right)$",
    "eq_kernel": r"$(\mathcal{K}\,v)(x)\ =\ \int_{D}\kappa(x,y)\,v(y)\,dy$",
    "eq_conv": r"$\kappa(x,y)=\kappa(x-y)\ \Rightarrow\ \mathcal{K}v\ =\ \mathcal{F}^{-1}\left(\mathcal{F}\kappa\ \cdot\ \mathcal{F}v\right)$",
    "eq_fno": r"$(\mathcal{K}\,v)(x)\ =\ \mathcal{F}^{-1}\left(R\ \cdot\ (\mathcal{F}\,v)\right)(x)$",
    "eq_modes": r"$(R\cdot\mathcal{F}v)_{k,l}\ =\ \sum_{j=1}^{d_v} R_{k,l,j}\,(\mathcal{F}v)_{k,j},\qquad |k_j|\leq k_{\max}$",
    "eq_loss": r"$\min_{\theta}\ \frac{1}{N}\sum_{j=1}^{N}\ \frac{\|\,G_{\theta}(a_j)-u_j\,\|_{L^2}}{\|\,u_j\,\|_{L^2}}$",
    "eq_burgers": r"$\partial_t u\ +\ \partial_x(u^2/2)\ =\ \nu\,\partial_{xx}u$",
    "eq_darcy": r"$-\nabla\cdot(a(x)\,\nabla u(x))\ =\ f(x)$",
    "eq_ns": r"$\partial_t w\ +\ u\cdot\nabla w\ =\ \nu\,\Delta w\ +\ f,\qquad \nabla\cdot u = 0$",
    "eq_complexity": r"$O(n\log n)$",
    "eq_params": r"$R\ \in\ \mathbb{C}^{\,k_{\max}\times d_v\times d_v}$",
}
for name, tex in EQS.items():
    fig = plt.figure(figsize=(8, 1.0))
    fig.text(0.5, 0.5, tex, ha="center", va="center", fontsize=23, color=INK)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.10, transparent=True)
    plt.close(fig)
    print("saved", name)

print("ALL FIGURES DONE")