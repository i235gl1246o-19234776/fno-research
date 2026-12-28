# -*- coding: utf-8 -*-
"""Сборка ноутбука FNO-детекции чёрных точек на белых деталях (без обучения)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3.14 (FNO)", "language": "python", "name": "fno314"}
nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
C = []


def md(t):
    C.append(nbf.v4.new_markdown_cell(t.strip()))


def code(t):
    C.append(nbf.v4.new_code_cell(t.strip()))


md("""
# Fourier Neural Operator для распознавания чёрных точек на белых деталях

**Задача.** На фотографиях белых пластиковых деталей (крышки/заглушки) требуется распознавать
дефекты — мелкие чёрные точки. Датасет дефектных деталей:
`C:\\Users\\zkovd\\Desktop\\Архив\\Хак_Тольятти2324.09\\defect`
(рядом лежит папка `good` с годными деталями — используется как отрицательный класс).

**Подход.** FNO (Li et al., ICLR 2021, arXiv:2010.08895) применяется как оператор
«изображение детали ↦ карта вероятности дефекта»:

* вход — одноканальное изображение детали (функция на 2D-области);
* выход — попиксельная карта вероятности чёрной точки (сегментация дефекта);
* вердикт «дефект есть / нет» получается из карты (число пикселей выше порога).

Разметки масок в датасете нет, поэтому обучающие маски строятся **эвристически** (псевдо-разметка):
чёрная точка = компактное тёмное пятно на локально светлом фоне детали.
Метки папок при этом — ground truth: **каждый снимок `defect` содержит дефект**, `good` — годные детали.
Эвристика же используется как классический baseline-детектор без обучения.

> ⚠️ **По условию задачи модель НЕ обучается.** Ноутбук строит архитектуру FNO, готовит данные
> и псевдо-разметку, проверяет forward pass и inference-пайплайн на случайных весах и оценивает
> baseline-детектор. Функция обучения определена, но **не вызывается**; вызов оставлен закомментированным.

**Содержание:** данные и EDA → псевдо-разметка → архитектура FNO → forward pass → Dataset/DataLoader →
loss/метрики → baseline без обучения → (необязательное) обучение → inference → выводы.

Теоретическая база: см. `FNO_исследование.md` и `FNO_презентация.pptx` в этой же папке.
""")

code("""
import os, sys, time, json, math, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

# ----------------------------- конфигурация -----------------------------
DATA_ROOT   = Path(r"C:\\Users\\zkovd\\Desktop\\Архив\\Хак_Тольятти2324.09")
DEFECT_DIR  = DATA_ROOT / "defect"
GOOD_DIR    = DATA_ROOT / "good"          # отрицательный класс (если существует)
OUT_DIR     = Path.cwd() / "out"          # сюда сохраняются ключевые картинки
OUT_DIR.mkdir(exist_ok=True)

IMG_SIZE    = 768          # точки субпиксельные на 512 — нужно разрешение выше
MODES       = 16           # k_max: число обучаемых мод Фурье на измерение
WIDTH       = 32           # d_v: каналы скрытого представления
N_LAYERS    = 4            # число Fourier-слоёв
BATCH_SIZE  = 4
SEED        = 42
MIN_PIX     = 2            # минимум пикселей маски для вердикта "дефект есть"
CKPT_PATH   = Path.cwd() / "fno_defect_best.pt"

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| device:", DEVICE)
print("defect dir exists:", DEFECT_DIR.exists(), "| good dir exists:", GOOD_DIR.exists())
""")

md("""
## 1. Данные и EDA

В папке `defect` — фотографии деталей с чёрными точками, в `good` — годные детали.
Часть снимков сделана на светлом фоне, часть — на тёмном (с тенями по краю детали),
поэтому детектор должен опираться на **локальный контраст**, а не на глобальный порог яркости.
""")

code("""
def list_images(d):
    if not d.exists():
        return []
    return sorted([p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")])

defect_paths = list_images(DEFECT_DIR)
good_paths   = list_images(GOOD_DIR)
all_paths    = defect_paths + good_paths
labels       = [1] * len(defect_paths) + [0] * len(good_paths)
print(f"defect: {len(defect_paths)} изображений | good: {len(good_paths)} | всего: {len(all_paths)}")

sizes = [Image.open(p).size for p in all_paths[:12]]
print("примеры исходных разрешений (W×H):", sizes[:6])

def load_gray(p, size=IMG_SIZE):
    im = Image.open(p).convert("L").resize((size, size), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)

fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
for ax, p in zip(axes[0], defect_paths[:4]):
    ax.imshow(load_gray(p), cmap="gray"); ax.set_title(f"defect: {p.name[:26]}", fontsize=9); ax.axis("off")
for ax, p in zip(axes[1], (good_paths[:4] if good_paths else defect_paths[4:8])):
    ax.imshow(load_gray(p), cmap="gray"); ax.set_title(f"good: {p.name[:26]}", fontsize=9); ax.axis("off")
fig.suptitle("Примеры датасета: белые детали, дефекты — мелкие чёрные точки", fontsize=13)
fig.tight_layout(); fig.savefig(OUT_DIR / "eda.png", dpi=110); plt.show()
""")

md("""
## 2. Псевдо-разметка: эвристика «тёмное пятно внутри белой детали»

Разметки масок нет. Строим псевдо-маску дефекта в два этапа:

**Этап A — маска детали.** Порог Оцу по медианно-сглаженному изображению → connected-компоненты;
оставляем крупные компоненты с высокой средней яркостью (деталь — самое светлое крупное пятно кадра),
заливаем дыры и эродируем на 2 px, чтобы уйти от теневой кромки и фона (в т.ч. текстурированного).

**Этап B — точки внутри детали.** Кандидат: пиксель заметно темнее локального фона
(`med - gray > 25`, `gray < 200`); оставляем компактные компоненты площади 1…200 px
(extent > 0.25, aspect ≤ 4) — это отсекает тени-дуги и крупные тёмные области.
Дополнительно: кольцо вокруг пятна (dilation 3 px) должно быть светлым —
среднее по кольцу ≥ 75-го перцентиля яркости кадра: настоящая точка лежит на белой
поверхности детали, а шум фона/кромки окружён более тёмными пикселями.

> **Ground truth по папкам:** каждый снимок `defect` гарантированно содержит дефект (чёрную точку),
> `good` — годные детали (отрицательный класс). Поэтому **recall по `defect` — истинная полнота обнаружения**,
> а срабатывания на `good` — ложные тревоги эвристики (тени по кромке, волокна, текстура фона).
> Сложность задачи: точки мелкие и местами субпиксельные (см. кроп ниже), а на годных деталях есть
> похожие тёмные артефакты — чистым порогом их не разделить идеально.
> Псевдо-маски шумные из-за несовершенства эвристики: для продакшена их валидируют вручную / уточняют self-training.
> Для обучения псевдо-маски дополнительно **очищаются метками папок** (§5): `good` → заведомо пустая маска;
> `defect` с пустой маской ищется ослабленным порогом; совсем не локализованные дефекты помечаются
> для ручной разметки. Baseline в §7 остаётся полностью без меток (чистая эвристика).
""")

code("""
def otsu_threshold(g_u8):
    hist = np.bincount(g_u8.ravel().astype(np.int32), minlength=256).astype(np.float64)
    total = hist.sum(); sum_all = np.dot(np.arange(256), hist)
    sb = wb = best = 0.0; thr = 0
    for t in range(256):
        wb += hist[t]
        if wb == 0: continue
        wf = total - wb
        if wf == 0: break
        sb += t * hist[t]
        d = sb / wb - (sum_all - sb) / wf
        var = wb * wf * d * d
        if var > best: best = var; thr = t
    return thr


def part_mask(med, erode=3):
    \"\"\"Маска белой детали: самые светлые крупные компоненты, без кромки и фона.\"\"\"
    thr = otsu_threshold(med.astype(np.uint8))
    p95 = float(np.percentile(med, 95))
    keep_mean = thr + 0.35 * (p95 - thr)
    lab, n = ndi.label(med > (thr - 5))
    pm = np.zeros(med.shape, bool)
    if n:
        means = ndi.mean(med, lab, index=np.arange(1, n + 1))
        sizes = ndi.sum(med > (thr - 5), lab, index=np.arange(1, n + 1))
        for i in range(1, n + 1):
            if sizes[i - 1] >= 0.02 * med.size and means[i - 1] >= keep_mean:
                pm |= (lab == i)
    pm = ndi.binary_fill_holes(pm)
    return ndi.binary_erosion(pm, iterations=erode)


def detect_dark_spots(gray_u8, diff_thr=25, dark_thr=200,
                      min_area=1, max_area=200, med_size=15, erode=2, ring_q=75):
    \"\"\"Эвристическая маска чёрных точек внутри белой детали. gray_u8: uint8 [H,W].
    ring_q=None отключает фильтр светлого кольца (ослабленный режим поиска).\"\"\"
    g = gray_u8.astype(np.float32)
    med = ndi.median_filter(g, size=med_size)
    pm = part_mask(med, erode=erode)
    p_ring = float(np.percentile(g, ring_q)) if ring_q else None
    cand = (med - g > diff_thr) & (g < dark_thr) & pm
    lab, n = ndi.label(cand)
    mask = np.zeros_like(cand)
    kept = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        comp = (lab[sl] == i)
        area = int(comp.sum())
        if area < min_area or area > max_area:
            continue
        h, w = comp.shape
        if area / (h * w) < 0.25 or max(h, w) / max(1, min(h, w)) > 4:
            continue
        if p_ring is not None:
            slp = tuple(slice(max(0, s.start - 4), min(d, s.stop + 4)) for s, d in zip(sl, g.shape))
            comp_p = (lab[slp] == i)
            ring = ndi.binary_dilation(comp_p, iterations=3) & ~comp_p
            if ring.sum() == 0 or g[slp][ring].mean() < p_ring:
                continue
        mask[sl] |= comp
        kept.append((area, sl))
    return mask.astype(np.float32), kept

fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
samples = defect_paths[:3] + (good_paths[:1] if good_paths else defect_paths[3:4])
for ax, p in zip(axes[0], samples):
    g = load_gray(p)
    ax.imshow(g, cmap="gray"); ax.set_title(f"исходник: {p.name[:24]}", fontsize=9); ax.axis("off")
for ax, p in zip(axes[1], samples):
    g = load_gray(p)
    m, kept = detect_dark_spots(g)
    ax.imshow(g, cmap="gray")
    ys, xs = np.nonzero(m)
    ax.scatter(xs, ys, s=14, facecolors="none", edgecolors="red", linewidths=1.2)
    ax.set_title(f"псевдо-маска: {len(kept)} пятен, {int(m.sum())} px", fontsize=9); ax.axis("off")
fig.suptitle("Псевдо-разметка / baseline-детектор: красным — найденные чёрные точки", fontsize=13)
fig.tight_layout(); fig.savefig(OUT_DIR / "pseudo.png", dpi=110); plt.show()

# --- сложные случаи: субпиксельная точка (defect) и похожий тёмный артефакт (good) ---
def center_crop(p, frac=0.6):
    im = Image.open(p).convert("L"); w, h = im.size
    x0, y0 = int(w * (0.5 - frac / 2)), int(h * (0.5 - frac / 2))
    return np.asarray(im.crop((x0, y0, x0 + int(w * frac), y0 + int(h * frac))).resize((640, 640)))

g_good = next((p for p in good_paths if "112331" in p.name), good_paths[0] if good_paths else defect_paths[0])
g_def  = next((p for p in defect_paths if "113306_659" in p.name), defect_paths[0])
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(center_crop(g_good), cmap="gray")
axes[0].set_title(f"GOOD {g_good.name}: тёмный артефакт (волокно/тень) — ложная тревога", fontsize=10); axes[0].axis("off")
axes[1].imshow(center_crop(g_def), cmap="gray")
axes[1].set_title(f"DEFECT {g_def.name}: точка субпиксельная — эвристика её пропускает", fontsize=10); axes[1].axis("off")
fig.suptitle("Сложные случаи: слабые точки в defect и похожие артефакты в good", fontsize=12)
fig.tight_layout(); fig.savefig(OUT_DIR / "hard_cases.png", dpi=110); plt.show()
""")

md("""
## 3. Архитектура FNO (сегментация дефектов)

Классический FNO из arXiv:2010.08895, адаптированный под dense-prediction:

* **Lifting `P`**: 1×1 свёртка 1 → `WIDTH` каналов;
* **4 Fourier-слоя**: `v ← σ( BN( SpectralConv(v) + W·v ) )`, где
  `SpectralConv(v) = IFFT( R · FFT(v) )` — обучаемый комплексный тензор `R`
  на низких модах (`MODES` на измерение), высокие моды обнуляются;
  `W` — локальная 1×1 свёртка (сохраняет границы и высокие частоты — критично для мелких точек);
  `BN` — BatchNorm после суммы веток (как в оригинальной статье): стабилизирует масштаб сигнала;
* **Projection `Q`**: 1×1 свёртки `WIDTH → 128 → 1` (логит карты дефекта).

Сигмоида даёт карту вероятности; вердикт по изображению — число пикселей выше 0.5.
Инвариантность к дискретизации FNO здесь означает: одну обученную модель можно
применять к снимкам любого разрешения (точки — высокочастотная структура, их восстанавливают
ветка `W` и нелинейности между слоями).
""")

code("""
class SpectralConv2d(nn.Module):
    \"\"\"Свёртка через спектр: обучаемые веса только на низких модах Фурье.\"\"\"
    def __init__(self, in_c, out_c, modes1, modes2):
        super().__init__()
        self.modes1, self.modes2 = modes1, modes2
        scale = 1.0 / (in_c * out_c)
        self.w1 = nn.Parameter(scale * torch.rand(in_c, out_c, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(in_c, out_c, modes1, modes2, dtype=torch.cfloat))

    @staticmethod
    def _mul(x, w):
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x):
        b, c, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(b, self.w1.shape[1], h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1, m2 = min(self.modes1, h), min(self.modes2, w // 2 + 1)
        out_ft[:, :, :m1, :m2]   = self._mul(x_ft[:, :, :m1, :m2],   self.w1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2]  = self._mul(x_ft[:, :, -m1:, :m2],  self.w2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNOBlock2d(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes, modes)
        self.local = nn.Conv2d(width, width, 1)
        self.bn = nn.BatchNorm2d(width)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.spectral(x) + self.local(x)))


class FNO2d(nn.Module):
    \"\"\"FNO-сегментатор: изображение (B,1,H,W) -> логит карты дефекта (B,1,H,W).\"\"\"
    def __init__(self, modes=MODES, width=WIDTH, n_layers=N_LAYERS, in_c=1, out_c=1):
        super().__init__()
        self.lift = nn.Conv2d(in_c, width, 1)
        self.blocks = nn.ModuleList([FNOBlock2d(width, modes) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, out_c, 1))

    def forward(self, x):
        v = self.lift(x)
        for blk in self.blocks:
            v = blk(v)
        return self.proj(v)

    @torch.no_grad()
    def predict_proba(self, x):
        return torch.sigmoid(self.forward(x))


model = FNO2d().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(model.__class__.__name__, f"| параметров: {n_params/1e6:.2f}M")
print("архитектура:", model)
""")

md("""
## 4. Forward pass на случайных весах (модель не обучена)

Проверяем, что оператор корректно отображает батч изображений в батч карт дефектов,
и смотрим на выход **необученной** модели: это пространственный шум случайной инициализации — ожидаемо,
осмысленные карты появятся только после обучения (которое по условию не выполняется).
""")

code("""
demo_paths = defect_paths[:BATCH_SIZE]
batch = np.stack([load_gray(p) for p in demo_paths]).astype(np.float32) / 255.0
x = torch.from_numpy(batch).unsqueeze(1).to(DEVICE)          # (B,1,H,W)

t0 = time.time()
with torch.no_grad():
    logits = model(x)
    prob = torch.sigmoid(logits)
dt = time.time() - t0
print("input :", tuple(x.shape), "| output:", tuple(prob.shape), f"| forward: {dt:.2f}s на {DEVICE}")
print("статистика выхода необученной модели: mean=%.3f std=%.3f min=%.3f max=%.3f"
      % (prob.mean().item(), prob.std().item(), prob.min().item(), prob.max().item()))

fig, axes = plt.subplots(2, BATCH_SIZE, figsize=(15, 7))
for j in range(BATCH_SIZE):
    axes[0, j].imshow(batch[j], cmap="gray"); axes[0, j].set_title(f"вход: {demo_paths[j].name[:22]}", fontsize=9); axes[0, j].axis("off")
    axes[1, j].imshow(prob[j, 0].cpu().numpy(), cmap="magma", vmin=0, vmax=1)
    axes[1, j].set_title("выход FNO (случайные веса)", fontsize=9); axes[1, j].axis("off")
fig.suptitle("Forward pass пайплайна: изображение → карта дефекта (веса случайные, обучения не было)", fontsize=13)
fig.tight_layout(); fig.savefig(OUT_DIR / "untrained.png", dpi=110); plt.show()
""")

md("""
## 5. Dataset и DataLoader + очистка псевдо-разметки ground truth'ом

`DefectDataset` возвращает `(изображение, псевдо-маска, метка папки, путь)`.
Метки папок — ground truth: `defect → 1` (дефект есть всегда), `good → 0`.

Псевдо-маски для обучения **очищаются метками папок**:
* `good` → заведомо пустая маска (ложные тревоги эвристики не попадают в обучающие таргеты);
* `defect` → маска эвристики; если она пуста — повторный поиск ослабленным порогом
  (`diff_thr=15`, без ring-фильтра): дефект гарантированно есть, ищем агрессивнее;
* если и это не помогло — снимок попадает в `ds.unlocalized` (нужна ручная разметка точки).

`raw_mask()` — чистая эвристика без меток (используется baseline'ом в §7).
Всё кэшируется: маски считаются один раз на изображение.
""")

code("""
class DefectDataset(Dataset):
    def __init__(self, paths, labels, size=IMG_SIZE):
        self.paths, self.labels, self.size = list(paths), list(labels), size
        self._cache = {}
        self.unlocalized = []

    def __len__(self):
        return len(self.paths)

    def gray(self, i):
        if i not in self._cache:
            self._cache[i] = load_gray(self.paths[i], self.size)
        return self._cache[i]

    def raw_mask(self, i):
        \"\"\"Чистая эвристика, без меток папки (для baseline).\"\"\"
        key = ("raw", i)
        if key not in self._cache:
            m, _ = detect_dark_spots(self.gray(i))
            self._cache[key] = m
        return self._cache[key]

    def mask(self, i):
        \"\"\"Псевдо-маска для обучения, очищенная ground truth'ом папки.\"\"\"
        key = ("m", i)
        if key not in self._cache:
            if self.labels[i] == 0:
                m = np.zeros((self.size, self.size), np.float32)
            else:
                m = self.raw_mask(i)
                if m.sum() == 0:
                    m, _ = detect_dark_spots(self.gray(i), diff_thr=15, ring_q=None)
                    self._cache[("relax", i)] = m
                if m.sum() == 0:
                    self.unlocalized.append(str(self.paths[i]))
            self._cache[key] = m
        return self._cache[key]

    def __getitem__(self, i):
        g = self.gray(i).astype(np.float32) / 255.0
        m = self.mask(i)
        return (torch.from_numpy(g).unsqueeze(0),
                torch.from_numpy(m).unsqueeze(0),
                int(self.labels[i]),
                str(self.paths[i]))


ds = DefectDataset(all_paths, labels)
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

idx = np.random.RandomState(SEED).permutation(len(ds))
n_val = max(8, int(0.2 * len(ds)))
val_idx, train_idx = idx[:n_val], idx[n_val:]
train_loader = DataLoader(torch.utils.data.Subset(ds, train_idx), batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(torch.utils.data.Subset(ds, val_idx),   batch_size=BATCH_SIZE, shuffle=False)
print(f"train: {len(train_idx)} | val: {len(val_idx)}")

xb, mb, yb, pb = next(iter(loader))
print("batch img:", tuple(xb.shape), "| batch mask:", tuple(mb.shape),
      "| labels:", yb.tolist(), "| px маски на батч:", mb.sum().item())

# --- прогрев кэша + статистика очистки псевдо-разметки ---
t0 = time.time()
for i in range(len(ds)):
    ds.mask(i)
n_relax = sum(1 for k, v in ds._cache.items() if isinstance(k, tuple) and k[0] == "relax" and v.sum() > 0)
n_def_empty = sum(1 for i in range(len(ds)) if ds.labels[i] == 1 and ds.raw_mask(i).sum() == 0)
print(f"псевдо-маски готовы за {time.time()-t0:.0f}s")
print(f"good-масок обнулено по ground truth: {sum(1 for y in ds.labels if y == 0)}")
print(f"defect с пустой маской эвристики: {n_def_empty} | из них восстановлено ослабленным порогом: {n_relax}")
print(f"defect без локализации (в ручную разметку): {len(ds.unlocalized)}")
for p in ds.unlocalized:
    print("   ", Path(p).name)
""")

md("""
## 6. Loss и метрики

* **Loss** (для будущего обучения): BCE + soft-Dice — стандарт для редких мелких объектов.
* **Метрики сегментации**: Dice / IoU по псевдо-маске.
* **Image-level**: вердикт «дефект есть» = число пикселей карты выше 0.5 ≥ `MIN_PIX`;
  сверяется с меткой папки (accuracy / precision / recall / F1).
""")

code("""
def bce_dice_loss(logits, target, eps=1.0):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps)
    return bce + (1 - dice).mean()


def dice_iou(prob, target, thr=0.5, eps=1.0):
    p = (prob > thr).float()
    inter = (p * target).sum(dim=(1, 2, 3))
    union = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - inter
    dice = (2 * inter + eps) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps)
    iou = (inter + eps) / (union + eps)
    return dice.mean().item(), iou.mean().item()


def verdict_from_mask(mask, min_pix=MIN_PIX):
    return int(mask.sum() >= min_pix)


@torch.no_grad()
def evaluate_segmentation(model, loader, device=DEVICE):
    model.eval()
    dices, ious, rows = [], [], []
    for xb, mb, yb, pb in loader:
        xb, mb = xb.to(device), mb.to(device)
        prob = model.predict_proba(xb)
        d, i = dice_iou(prob, mb)
        dices.append(d); ious.append(i)
        for j in range(len(yb)):
            rows.append({"path": pb[j], "label": int(yb[j]),
                         "pred": verdict_from_mask(prob[j, 0].cpu().numpy()),
                         "dice": d})
    return float(np.mean(dices)), float(np.mean(ious)), rows


def classification_report(rows):
    y = np.array([r["label"] for r in rows]); p = np.array([r["pred"] for r in rows])
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    acc = (tp + tn) / max(1, len(y))
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}
""")

md("""
## 7. Baseline без обучения: эвристический детектор на всём датасете

Единственный «работающий прямо сейчас» детектор — эвристика из §2 (обучение не требуется).
Метки папок — ground truth: **все `defect` содержат дефект**, `good` — нет. Поэтому recall по `defect`
показывает истинную полноту обнаружения, а precision/FP по `good` — ложные тревоги на тенях/волокнах/текстуре.
Компромисс «полнота ↔ точность» регулируется порогами эвристики; обученный FNO должен его превзойти.
""")

code("""
t0 = time.time()
rows_base = []
for i in range(len(ds)):
    m = ds.raw_mask(i)   # чистая эвристика, без меток папки
    rows_base.append({"path": str(ds.paths[i]), "label": int(ds.labels[i]),
                      "pred": verdict_from_mask(m), "n_spots_px": int(m.sum())})
rep_base = classification_report(rows_base)
print(f"baseline посчитан за {time.time()-t0:.1f}s")
print(json.dumps(rep_base, indent=2, ensure_ascii=False))
rd = np.mean([r["pred"] for r in rows_base if r["label"] == 1])
rg = np.mean([r["pred"] for r in rows_base if r["label"] == 0])
print(f"доля снимков с найденными точками: defect={rd:.2f}, good={rg:.2f}")
print("Все defect-снимки содержат дефект → recall = истинная полнота обнаружения;")
print("срабатывания на good — ложные тревоги эвристики (тени/волокна/текстура).")

fp = [r for r in rows_base if r["label"] == 0 and r["pred"] == 1][:3]
fn = [r for r in rows_base if r["label"] == 1 and r["pred"] == 0][:3]
print("примеры FP (good, ложная тревога эвристики):", [Path(r['path']).name for r in fp])
print("примеры FN (defect, ПРОПУЩЕННЫЙ настоящий дефект):", [Path(r['path']).name for r in fn])

show = (defect_paths[:2] + (good_paths[:1] if good_paths else []) +
        [Path(r["path"]) for r in fn[:1]])
fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4.4))
for ax, p in zip(np.atleast_1d(axes), show):
    g = load_gray(p); m, kept = detect_dark_spots(g)
    ax.imshow(g, cmap="gray")
    for area, sl in kept:
        y0, y1 = sl[0].start, sl[0].stop; x0, x1 = sl[1].start, sl[1].stop
        ax.add_patch(plt.Rectangle((x0 - 2, y0 - 2), (x1 - x0) + 4, (y1 - y0) + 4,
                                   fill=False, edgecolor="red", lw=1.5))
    ax.set_title(f"{p.name[:24]}\\nточек: {len(kept)}", fontsize=9); ax.axis("off")
fig.suptitle("Baseline-детектор (без обучения): рамки — найденные чёрные точки", fontsize=13)
fig.tight_layout(); fig.savefig(OUT_DIR / "baseline_examples.png", dpi=110); plt.show()
""")

md("""
## 8. Обучение — определено, но НЕ запускается (по условию задачи)

Ниже — референсная функция обучения (BCE+Dice, AdamW, чекпоинт лучшей val-Dice).
**Вызов закомментирован намеренно**: модель в этом ноутбуке остаётся необученной.
Когда обучение понадобится — раскомментируйте последнюю строку ячейки.
""")

code("""
def train(model, train_loader, val_loader, epochs=30, lr=1e-3, device=DEVICE, ckpt=CKPT_PATH):
    \"\"\"Обучение FNO-сегментатора. В этом ноутбуке НЕ вызывается (условие задачи).\"\"\"
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = -1.0
    for ep in range(1, epochs + 1):
        model.train(); tot = 0.0
        for xb, mb, yb, pb in train_loader:
            xb, mb = xb.to(device), mb.to(device)
            opt.zero_grad()
            loss = bce_dice_loss(model(xb), mb)
            loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        vd, vi, _ = evaluate_segmentation(model, val_loader, device)
        print(f"epoch {ep:02d} | train loss {tot/len(train_loader.dataset):.4f} | val dice {vd:.4f} iou {vi:.4f}")
        if vd > best:
            best = vd
            torch.save({"state_dict": model.state_dict(),
                        "config": {"modes": MODES, "width": WIDTH, "layers": N_LAYERS,
                                   "img_size": IMG_SIZE}, "val_dice": best}, ckpt)
    print("best val dice:", best, "| checkpoint:", ckpt)
    return best


def load_checkpoint(model, path=CKPT_PATH, device=DEVICE):
    \"\"\"Загрузка обученных весов (когда они появятся).\"\"\"
    blob = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    return model

# train(model, train_loader, val_loader, epochs=30)   # <-- НЕ запускать по условию задачи
print("Функция train() определена, но не вызывалась: модель остаётся необученной.")
print("Параметров в модели:", sum(p.numel() for p in model.parameters()))
""")

md("""
## 9. Inference-пайплайн

Функция `infer()` принимает путь к снимку и возвращает карту вероятности,
список найденных пятен и вердикт. Ниже — прогон на **необученной** модели
рядом с baseline: видно, что пайплайн работает end-to-end, но качество карты
появится только после обучения (или загрузки чекпоинта через `load_checkpoint`).
""")

code("""
@torch.no_grad()
def infer(model, path, size=IMG_SIZE, thr=0.5, min_pix=MIN_PIX, device=DEVICE):
    model.eval()
    g = load_gray(Path(path), size)
    x = torch.from_numpy(g.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(device)
    prob = model.predict_proba(x)[0, 0].cpu().numpy()
    binm = (prob > thr).astype(np.float32)
    lab, n = ndi.label(binm)
    spots = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        area = int((lab[sl] == i).sum())
        if area >= min_pix:
            spots.append({"area": area,
                          "bbox": [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop],
                          "score": float(prob[sl][lab[sl] == i].mean())})
    return {"prob": prob, "mask": binm, "spots": spots,
            "defect": int(len(spots) > 0 or binm.sum() >= min_pix), "path": str(path)}


show = defect_paths[:3] + (good_paths[:1] if good_paths else [])
fig, axes = plt.subplots(3, len(show), figsize=(4.2 * len(show), 11))
for j, p in enumerate(show):
    g = load_gray(p)
    res = infer(model, p)
    mb, kept = detect_dark_spots(g)
    axes[0, j].imshow(g, cmap="gray"); axes[0, j].set_title(f"вход: {p.name[:22]}", fontsize=9); axes[0, j].axis("off")
    axes[1, j].imshow(res["prob"], cmap="magma", vmin=0, vmax=1)
    axes[1, j].set_title(f"FNO (не обучена): defect={res['defect']}", fontsize=9); axes[1, j].axis("off")
    axes[2, j].imshow(g, cmap="gray")
    ys, xs = np.nonzero(mb)
    axes[2, j].scatter(xs, ys, s=12, facecolors="none", edgecolors="red", linewidths=1.0)
    axes[2, j].set_title(f"baseline: defect={verdict_from_mask(mb)}", fontsize=9); axes[2, j].axis("off")
fig.suptitle("Inference-пайплайн: вход → карта FNO (случайные веса) → baseline-детектор", fontsize=13)
fig.tight_layout(); fig.savefig(OUT_DIR / "inference.png", dpi=110); plt.show()

for p in show:
    r = infer(model, p)
    print(f"{p.name[:32]:34s} FNO-вердикт={r['defect']} (не обучена) | baseline-вердикт={verdict_from_mask(detect_dark_spots(load_gray(p))[0])}")
""")

md("""
## 10. Выводы и следующие шаги

**Что сделано (без обучения модели):**
* разобран датасет `defect` (+ `good` как отрицательный класс), показана вариативность фона;
* построена псевдо-разметка чёрных точек (локальный контраст + фильтр компактных компонент);
* реализован FNO-сегментатор (спектральная свёртка на низких модах + локальная ветка) и проверен forward pass;
* собраны Dataset/DataLoader, loss (BCE+Dice) и метрики (Dice/IoU + image-level);
  псевдо-маски очищены ground truth'ом папок (good → пусто; defect без локализации → в ручную разметку);
* оценён baseline-детектор без обучения на всём датасете против ground truth папок (recall по defect = полнота обнаружения; см. §7);
* готовы функции `train()` / `load_checkpoint()` / `infer()` — обучение намеренно не выполнялось.

**Следующие шаги (вне условия этой задачи):**
1. раскомментировать вызов `train(...)` и обучить FNO на псевдо-масках; сравнить с baseline по image-level F1;
2. уточнить разметку: ручная валидация масок / self-training / активное обучение на спорных кадрах;
3. аугментации (яркость/контраст/повороты), балансировка кадров с тёмным фоном;
4. при необходимости — классификационная голова (pooling по карте) вместо порога;
5. деплой: `infer()` + ONNX-экспорт (в исходной папке хакатона уже есть `best.onnx` как ориентир формата).

**Ссылки:** Li et al., *Fourier Neural Operator for Parametric PDEs*, ICLR 2021 (arXiv:2010.08895);
Kovachki et al., JMLR 2023 (arXiv:2108.08481). Подробный разбор — `FNO_исследование.md`.
""")

nb["cells"] = C
out = Path(__file__).parent / "FNO_defect_detection.ipynb"
nbf.write(nb, out)
print("saved", out, "cells:", len(C))