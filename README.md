# FNO Research: нейронные операторы Фурье — исследование и прикладные проекты

Репозиторий объединяет исследование **Fourier Neural Operator (FNO)** (Li et al., ICLR 2021, arXiv:2010.08895) и два прикладных проекта на его основе:

1. **TESS-транзиты экзопланет** (главный проект, 2026): FNO1d для верификации кандидатов TESS по реальным кривым блеска — отличить планету от ложного срабатывания и локализовать транзит по фазе. Ноутбук `TESS_FNO_transit.ipynb`, HTML-отчёт `TESS_FNO_transit.html`, подробный отчёт `TESS_FNO_отчёт.md`. **Постер A1:** `TESS_FNO_постер_A1.pdf` (исходник `poster.html`, PNG-превью `TESS_FNO_постер_A1.png`).
2. **Дефектоскопия белых деталей**: FNO как сегментатор чёрных точек на фото деталей (ноутбук `FNO_defect_detection.ipynb`; модель по условию не обучалась — пайплайн, псевдо-разметка, baseline и архитектура).
3. **Исследование и презентация по FNO**: `FNO_исследование.md`, `FNO_презентация.pptx`, `FNO_презентация.pdf`, иллюстрации в `figs/`.

---

## 1. TESS-транзиты экзопланет с помощью FNO1d

### Задача
По реальной 2-минутной кривой блеска TESS (SPOC `PDCSAP_FLUX`), свёрнутой по эфемеридам TOI (`P`, `t0`) в 512 фазовых бинов, определить:
* **планета или ложное срабатывание (FP)** — классификация;
* **маску транзита по фазе** — sequence-голова;
* **глубину и длительность** транзита — вспомогательная регрессия.

### Данные
* Каталог TOI (NASA Exoplanet Archive TAP): 900 уникальных звёзд — **450 планет (TFOPWG CP+KP) / 450 FP**.
* 2-минутные SPOC light curves с MAST (сектора 1–40, по одному сектору на звезду).
* Препроцессинг: `QUALITY==0`, нормировка на медиану, удаление всплесков > +8·MAD, фолдинг фазы, 512 бинов, z-нормировка потока (σ бина), клип [−80, 20]σ; aux-признаки (10): log10(P), duration_h, duty, Teff, logg, R*, Tmag, 3 флага пропусков.
* Сплит по звёздам: 630 / 134 / 136 (train/val/test), сид 42.

В репозитории лежат уже подготовленные данные (`data/dataset_raw.npz`, `data/dataset_meta.csv`, `data/dataset_rel*.npz`, `data/selection.csv`, `data/split.npz`, `data/test_preds_*.npz`). Исходные FITS (~1.6 ГБ) в репозиторий не включены и скачиваются скриптами:
`get_tess_index.py` → `download_tess.py` / `expand_dataset.py` → `preprocess_tess.py`, `preprocess_multi.py`, `preprocess_rel.py`.

### Модель
**FNO1d** (715 545 параметров): `lift 1×1 conv → 4 × FNO-блок → две головы`.
FNO-блок: `h ← h + IFFT(R · FFT(h)) + Conv_k9_circular(h)`, затем `GroupNorm(8)` и `GELU`; `R ∈ C^{48×48×32}` — обучаемые веса на 32 низких модах (положительные и отрицательные частоты); локальная свёртка k=9 с циркулярным padding (периодичность фазы); ширина 48.
Головы: sequence (1×1 conv → маска транзита), scalar (two-tower: пулинг латента avg/attention/max + aux-башня, логиты складываются), регрессия `(log depth, log duration)`.
Loss: `BCE(cls) + 1.0·[masked BCE(mask) + Dice(mask)] + 0.05·SmoothL1(reg)`; аугментация (шум σ~U(0,0.4), случайное маскирование 5% бинов); AdamW, cosine, early stopping по val-loss, 3 сида.

### Результаты (test, 136 звёзд)

| Модель | ROC-AUC | AP |
|---|---|---|
| CNN1d (AstroNet-подобная) | 0.930 | 0.939 |
| **FNO + GBDT (fusion)** | **0.928** | **0.925** |
| BiLSTM | 0.923 | 0.927 |
| Transformer (патчи) | 0.919 | 0.912 |
| GBDT aux+shape (ручные признаки) | 0.917 | 0.911 |
| **FNO1d (k=9, наша)** | **0.915** | **0.915** |
| FNO1d (k=5) | 0.902 | 0.901 |
| GBDT aux (только метаданные) | 0.895 | 0.884 |
| MLP | 0.881 | 0.892 |
| GBDT shape (только форма) | 0.767 | 0.762 |

Bootstrap 95% CI разностей AUC: CNN − FNO = +0.015 [−0.005, +0.036]; GBDT-aux+shape − FNO = +0.002 [−0.030, +0.036]; fusion − CNN = +0.002 [−0.021, +0.026].

### Почему FNO лучше по совокупности критериев
* **Устойчивость к пропускам:** 60% удалённых фазовых бинов — FNO 0.915→**0.900**, CNN 0.931→**0.842**.
* **Устойчивость к шуму:** σ=2 (в единицах шума бина) — FNO **0.912** (Δ −0.003), CNN 0.907 (Δ −0.024).
* **Zero-shot перенос между сетками:** обучение на 256 бинах → тест 256/512/1024: FNO AP 0.705→0.688→0.668 (Δ −0.037), CNN 0.654→0.591→0.551 (Δ −0.103); AUC FNO Δ −0.012, CNN Δ −0.065.
* **Корректная периодичность:** FFT-свёртка циркулярна по построению, CNN с zero-padding ошибается на границе фазы ±0.5 (вторичное затмение FP).
* **Мультизадачность и интерпретируемость:** маска транзита (Dice 0.77), вероятность, глубина (r=0.73) и длительность (r=0.81) за один проход; спектральные веса визуализируемы.
* **Честно:** CNN на фиксированной полной сетке немного точнее (0.930 vs 0.915; разница незначима), в 8 раз легче (90K vs 715K параметров); поэтому итоговая рекомендация — FNO для неоднородных/пропущенных/разноразрешённых данных и fusion FNO+GBDT для максимальной точности.

### Файлы TESS-проекта
* `TESS_FNO_transit.ipynb` — ноутбук (обзор аналогов, данные, архитектура, результаты, устойчивость, ограничения, литература); `TESS_FNO_transit.html` — HTML-рендер; `TESS_FNO_отчёт.md` — текстовый отчёт.
* `models_tess.py`, `run_tess.py`, `tess_extra.py` — модели и обучение; `main_experiment.py` — основной прогон; `analyze_results.py` — таблицы/графики/CI; `fno_k9_seeds.py`, `fno_k.py`, `fno_5ch.py` — варианты FNO; `robustness_k9.py`, `robustness_test.py`, `resolution_test.py`, `resolution_k9.py`, `ablation_seq.py` — проверки устойчивости/инвариантности/абляции; `pred_figs.py`, `make_tess_figs.py`, `make_tess_notebook.py` — рисунки и сборка ноутбука.
* `figs_tess/` — 9 рисунков; `main_results.json`, `fno_k9_results.json`, `robustness_k9.json`, `resolution_k9.json`, `ablation_seq.json`, `analysis_summary.json`, `results_table.csv` — результаты.
* Чекпоинты: `ckpt_FNO_k9.pt`, `ckpt_FNO_k9_s43.pt`, `ckpt_FNO_k9_s44.pt`, `ckpt_CNN.pt`.

---

## 2. Дефектоскопия: чёрные точки на белых деталях (FNO, без обучения)

`FNO_defect_detection.ipynb` (и HTML) — пайплайн для распознавания чёрных точек на фото белых пластиковых деталей:
* датасет: 48 `defect` + 156 `good` (`C:\Users\zkovd\Desktop\Архив\Хак_Тольятти2324.09\defect` — локальный путь, в репо не включён);
* эвристическая псевдо-разметка (Оцу + маска детали + компактные тёмные пятна + фильтр кольца);
* FNO2d-сегментатор (`SpectralConv2d`, 4 блока, двухголовый выход), Dataset/DataLoader, loss BCE+Dice, метрики;
* baseline без обучения; `train()` определена, но по условию не вызывалась; есть `infer()` / `load_checkpoint()`.

---

## 3. Исследование и презентация по FNO

* `FNO_исследование.md` — подробный обзор: как строится FNO, где применяется, в чём выигрыш, ограничения, семейство архитектур, литература.
* `FNO_презентация.pptx` / `FNO_презентация.pdf` — 34 слайда с заметками докладчика.
* `figs/` — иллюстрации; `make_figs.py`, `make_pptx.py` — генерация.
* `FNO_defect_detection.*`, `make_notebook.py` — проект по дефектоскопии.

---

## Воспроизведение

```bash
pip install -r requirements.txt
```

Окружение, в котором выполнены эксперименты: Python 3.14, PyTorch 2.16.0+cpu, numpy 2.x, pandas, scipy, scikit-learn, matplotlib, astropy, lightkurve.

* **TESS-ноутбук** использует подготовленные `data/*.npz` и JSON-результаты; выполняется за ~30 секунд. Полное переобучение (`RETRAIN=True` в конце ноутбука или `python main_experiment.py`) — ~15–20 минут на CPU. Для повторного скачивания исходных FITS: `python get_tess_index.py`, `python download_tess.py 450 10`, `python expand_dataset.py 450`, затем `python preprocess_tess.py`.
* **Дефектоскопия**: `FNO_defect_detection.ipynb` требует локальный датасет (путь в начале ноутбука).

## Ключевые источники
1. Li Z. et al. *Fourier Neural Operator for Parametric Partial Differential Equations.* ICLR 2021. arXiv:2010.08895.
2. Kovachki N. et al. *Neural Operator: Learning Maps Between Function Spaces.* JMLR 24(89), 2023. arXiv:2108.08481.
3. Shallue C.J., Vanderburg A. *Identifying Exoplanets with Deep Learning.* AJ 155, 94 (2018). arXiv:1712.05044.
4. Ansdell M. et al. *Scientific Domain Knowledge Improves Exoplanet Transit Classification with Deep Learning.* ApJL 869, L7 (2018). arXiv:1810.13434.
5. Yu L. et al. *Identifying Exoplanets with Deep Learning III: Automated Triage and Vetting of TESS Candidates.* AJ 158, 25 (2019). arXiv:1904.02726.
6. Osborn H.P. et al. *Rapid Classification of TESS Planet Candidates with CNN.* A&A 633, A53 (2020). arXiv:1902.08544.
7. Valizadegan H. et al. *ExoMiner.* ApJS 258, 28 (2022). arXiv:2111.10009.
8. Kovács G., Zucker S., Mazeh T. *A box-fitting algorithm…* A&A 391, 369 (2002). astro-ph/0206099.
9. Hippke M., Heller R. *Transit Least Squares.* A&A 623, A39 (2019). arXiv:1901.02015.
10. Guerrero N.M. et al. *The TESS Objects of Interest Catalog from the TESS Prime Mission.* ApJS 254, 39 (2021). arXiv:2103.12538.
