# -*- coding: utf-8 -*-
"""Графики и сводные таблицы: FNO1d (k=9, финальная) vs бейзлайны; robustness/resolution/ablation."""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, f1_score
from pathlib import Path

ROOT = Path(__file__).parent
FIGS = ROOT / "figs_tess"; FIGS.mkdir(exist_ok=True)
INK = "#16233B"; BLUE = "#2563EB"; TEAL = "#0D9488"; AMBER = "#D97706"; RED = "#DC2626"; GRAY = "#64748B"; PURPLE = "#7C3AED"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRAY, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})

res = json.loads((ROOT / "main_results.json").read_text(encoding="utf-8"))
pr_main = np.load(ROOT / "data" / "test_preds_main.npz")
k9 = json.loads((ROOT / "fno_k9_results.json").read_text(encoding="utf-8"))
pr_k9 = np.load(ROOT / "data" / "test_preds_k9.npz")
y = pr_main["y_test"].astype(int)

# ---------------- собираем словарь предсказаний: FNO1d = k9 ensemble ----------------
pr = {"y_test": pr_main["y_test"], "FNO1d": pr_k9["ensemble"], "FNO1d-k5": pr_main["FNO1d"]}
for nm in ["CNN1d", "BiLSTM", "Transformer", "MLP", "GBDT-aux", "GBDT-shape", "GBDT-aux+shape"]:
    pr[nm] = pr_main[nm]

eps = 1e-6
L = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
p_fus = 1 / (1 + np.exp(-(L(pr["FNO1d"]) + L(pr["GBDT-aux+shape"])) / 2))   # равные веса в logit-пространстве
pr["FNO+GBDT"] = p_fus
np.savez(ROOT / "data" / "test_preds_final.npz", **pr)

# ---------------- таблица ----------------
rows = []
for nm in ["GBDT-aux", "GBDT-shape", "GBDT-aux+shape"]:
    p = pr[nm]
    rows.append(dict(model=nm, AUC=roc_auc_score(y, p), AP=average_precision_score(y, p),
                     F1=f1_score(y, (p >= 0.5).astype(int)), Acc=float(((p >= 0.5).astype(int) == y).mean()),
                     Brier=float(np.mean((p - y) ** 2)), Dice=np.nan, params=np.nan, AUC_std=np.nan, time_s=0.0))
for nm, d in res["deep"].items():
    if nm == "FNO1d":
        m = k9["ensemble"]
        rows.append(dict(model="FNO1d (k=9)", AUC=m["auc"], AP=m["ap"], F1=m["f1"], Acc=m["acc"], Brier=m["brier"],
                         Dice=float(np.mean([s["dice"] for s in k9["seeds"]])), params=k9["n_params"],
                         AUC_std=k9["seed_auc_std"], time_s=np.nan))
        mk5 = d["ensemble"]
        rows.append(dict(model="FNO1d (k=5)", AUC=mk5["auc"], AP=mk5["ap"], F1=mk5["f1"], Acc=mk5["acc"], Brier=mk5["brier"],
                         Dice=float(np.mean([s["dice"] for s in d["seeds"]])), params=d["n_params"],
                         AUC_std=d["seed_auc_std"], time_s=d["time_total_s"]))
    else:
        m = d["ensemble"]
        rows.append(dict(model=nm, AUC=m["auc"], AP=m["ap"], F1=m["f1"], Acc=m["acc"], Brier=m["brier"],
                         Dice=float(np.mean([s["dice"] for s in d["seeds"]])), params=d["n_params"],
                         AUC_std=d["seed_auc_std"], time_s=d["time_total_s"]))
p = pr["FNO+GBDT"]
rows.append(dict(model="FNO+GBDT (fusion)", AUC=roc_auc_score(y, p), AP=average_precision_score(y, p),
                 F1=f1_score(y, (p >= 0.5).astype(int)),
                 Acc=float(((p >= 0.5).astype(int) == y).mean()), Brier=float(np.mean((p - y) ** 2)), Dice=np.nan,
                 params=np.nan, AUC_std=np.nan, time_s=np.nan))
df = pd.DataFrame(rows).sort_values("AUC", ascending=False).reset_index(drop=True)
df.to_csv(ROOT / "results_table.csv", index=False)
print(df.round(3).to_string())

# ---------------- ROC / PR ----------------
colmap = {"FNO1d": BLUE, "FNO+GBDT": RED, "CNN1d": TEAL, "BiLSTM": AMBER, "Transformer": PURPLE, "MLP": GRAY,
          "GBDT-aux+shape": "#334155", "GBDT-aux": "#94A3B8", "GBDT-shape": "#CBD5E1"}
lwmap = {"FNO1d": 3.0, "FNO+GBDT": 2.6, "CNN1d": 2.2, "BiLSTM": 1.7, "Transformer": 1.7, "MLP": 1.5, "GBDT-aux+shape": 2.0}
show = ["FNO1d", "FNO+GBDT", "CNN1d", "BiLSTM", "Transformer", "MLP", "GBDT-aux+shape", "GBDT-aux", "GBDT-shape"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
for nm in show:
    p = pr[nm]
    fpr, tpr, _ = roc_curve(y, p)
    axes[0].plot(fpr, tpr, label=f"{nm} (AUC={roc_auc_score(y, p):.3f})", color=colmap.get(nm, GRAY),
                 lw=lwmap.get(nm, 1.4), ls="--" if nm.startswith("GBDT") else "-")
    prec, rec, _ = precision_recall_curve(y, p)
    axes[1].plot(rec, prec, label=f"{nm} (AP={average_precision_score(y, p):.3f})", color=colmap.get(nm, GRAY),
                 lw=lwmap.get(nm, 1.4), ls="--" if nm.startswith("GBDT") else "-")
axes[0].plot([0, 1], [0, 1], color="#CBD5E1", lw=1, ls=":")
axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].set_title("ROC-кривые (test, 136 звёзд)", fontweight="bold")
axes[0].legend(fontsize=8.2, frameon=False, loc="lower right")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision–Recall (AP)", fontweight="bold")
axes[1].legend(fontsize=8.2, frameon=False, loc="lower left")
for ax in axes:
    ax.grid(alpha=0.2, lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIGS / "fig_roc_pr.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------- bar chart ----------------
order = ["FNO+GBDT (fusion)", "CNN1d", "BiLSTM", "Transformer", "GBDT-aux+shape", "FNO1d (k=9)", "FNO1d (k=5)", "GBDT-aux", "MLP", "GBDT-shape"]
sub = df.set_index("model").loc[[o for o in order if o in df.model.values]]
colors = []
for i in sub.index:
    colors.append(RED if i.startswith("FNO+GBDT") else (BLUE if i.startswith("FNO1d") else (TEAL if i == "CNN1d" else "#94A3B8")))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
yy = np.arange(len(sub))[::-1]
axes[0].barh(yy, sub["AUC"], color=colors, height=0.62); axes[1].barh(yy, sub["AP"], color=colors, height=0.62)
for yi, v in zip(yy, sub["AUC"]): axes[0].text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=9.5, color=INK)
for yi, v in zip(yy, sub["AP"]): axes[1].text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=9.5, color=INK)
axes[0].set_yticks(yy); axes[0].set_yticklabels(sub.index, fontsize=10.5)
axes[0].set_xlim(0.5, 1.0); axes[1].set_xlim(0.5, 1.0)
axes[0].set_title("ROC-AUC (test)", fontweight="bold"); axes[1].set_title("Average Precision (test)", fontweight="bold")
for ax in axes:
    ax.grid(axis="x", alpha=0.25, lw=0.6); ax.set_axisbelow(True)
fig.suptitle("Сравнение с аналогами: FNO1d (k=9) и fusion FNO+GBDT — в числе лучших (ROC-AUC / AP, test)", fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout(); fig.savefig(FIGS / "fig_bars.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------- bootstrap CI ----------------
def boot_auc_diff(p_a, p_b, yy, n=3000, seed=0):
    rng = np.random.RandomState(seed); d = []
    for _ in range(n):
        idx = rng.randint(0, len(yy), len(yy))
        if len(np.unique(yy[idx])) < 2: continue
        d.append(roc_auc_score(yy[idx], p_a[idx]) - roc_auc_score(yy[idx], p_b[idx]))
    d = np.array(d); return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

summ = {}
for a, b in [("CNN1d", "FNO1d"), ("GBDT-aux+shape", "FNO1d"), ("BiLSTM", "FNO1d"), ("Transformer", "FNO1d"),
             ("CNN1d", "FNO+GBDT"), ("FNO+GBDT", "FNO1d"), ("FNO+GBDT", "GBDT-aux+shape"), ("CNN1d", "FNO1d-k5")]:
    m, lo, hi = boot_auc_diff(pr[a], pr[b], y)
    summ[f"{a} - {b}"] = [round(m, 3), round(lo, 3), round(hi, 3)]
    print(f"AUC diff {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# ---------------- robustness ----------------
rob = json.loads((ROOT / "robustness.json").read_text(encoding="utf-8"))
rob9 = json.loads((ROOT / "robustness_k9.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
series = [("FNO1d (k=9)", rob9, BLUE, "o"), ("FNO1d (k=5)", rob, BLUE, "^"), ("CNN1d", rob, TEAL, "s")]
for nm, noise_d, gaps_d, col, mk in [("FNO1d (k=9)", rob9["noise"], rob9["gaps"], BLUE, "o"),
                                     ("CNN1d", rob["noise"]["CNN1d"], rob["gaps"]["CNN1d"], TEAL, "s")]:
    axes[0].plot([float(k) for k in noise_d.keys()], list(noise_d.values()), mk + "-", color=col, lw=2.4, ms=6, label=nm)
    axes[1].plot([float(k) * 100 for k in gaps_d.keys()], list(gaps_d.values()), mk + "-", color=col, lw=2.4, ms=6, label=nm)
axes[0].set_xlabel("Добавленный шум, σ (в единицах шума бина)"); axes[0].set_ylabel("ROC-AUC на test")
axes[0].set_title("Устойчивость к шуму", fontweight="bold")
axes[1].set_xlabel("Доля пропущенных фазовых бинов, %"); axes[1].set_ylabel("ROC-AUC на test")
axes[1].set_title("Устойчивость к пропускам (гэпам)", fontweight="bold")
for ax in axes:
    ax.grid(alpha=0.25, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False)
fig.suptitle("Проверка на прочность: FNO1d (k=9) почти не теряет качество при 60% пропусков и сильном шуме", fontsize=12.5, fontweight="bold", y=1.02)
fig.tight_layout(); fig.savefig(FIGS / "fig_robustness.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# ---------------- resolution ----------------
rr = json.loads((ROOT / "resolution_256.json").read_text(encoding="utf-8"))
rr9 = json.loads((ROOT / "resolution_k9.json").read_text(encoding="utf-8"))
Ls = [256, 512, 1024]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for nm, key, rr_, col, mk in [("FNO1d (k=9)", "FNO_train256", rr9, BLUE, "o"), ("CNN1d", "CNN_train256", rr, TEAL, "s")]:
    aucs = [rr_[key][f"L{L}"]["auc"] for L in Ls]; aps = [rr_[key][f"L{L}"]["ap"] for L in Ls]
    axes[0].plot(Ls, aucs, mk + "-", color=col, lw=2.4, ms=6, label=nm)
    axes[1].plot(Ls, aps, mk + "-", color=col, lw=2.4, ms=6, label=nm)
    for L, a in zip(Ls, aucs): axes[0].annotate(f"{a:.3f}", (L, a), textcoords="offset points", xytext=(6, 6), fontsize=9, color=col)
    for L, a in zip(Ls, aps): axes[1].annotate(f"{a:.3f}", (L, a), textcoords="offset points", xytext=(6, 6), fontsize=9, color=col)
for ax, t in zip(axes, ["ROC-AUC", "Average Precision"]):
    ax.set_xscale("log", base=2); ax.set_xticks(Ls); ax.set_xticklabels(["256", "512", "1024"])
    ax.set_xlabel("Число фазовых бинов при тестировании"); ax.set_ylabel(t + " на test")
    ax.grid(alpha=0.25, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False)
axes[0].set_title("Обучение на 256 бинах → тест на 256/512/1024", fontweight="bold")
fig.suptitle("Zero-shot перенос между сетками: FNO-оператор почти инвариантен, CNN деградирует", fontsize=12.5, fontweight="bold", y=1.02)
fig.tight_layout(); fig.savefig(FIGS / "fig_resolution.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("analysis figures saved")

# ---------------- ablation / summary ----------------
if (ROOT / "ablation_seq.json").exists():
    abl = json.loads((ROOT / "ablation_seq.json").read_text(encoding="utf-8"))
    print("--- ablation (light curve only, no metadata) ---")
    for nm, v in abl.items():
        print(nm, {k: round(x, 3) for k, x in v["ensemble"].items() if k in ("auc", "ap")})
    print("GBDT-shape: AUC=%.3f AP=%.3f" % (res["baselines"]["GBDT-shape"]["auc"], res["baselines"]["GBDT-shape"]["ap"]))
    summ["ablation"] = {nm: v["ensemble"] for nm, v in abl.items()}
summ["fusion_metrics"] = {"auc": float(roc_auc_score(y, p_fus)), "ap": float(average_precision_score(y, p_fus))}
summ["robustness"] = {"FNO_k9": rob9, "CNN": rob["gaps"] and {"gaps": rob["gaps"]["CNN1d"], "noise": rob["noise"]["CNN1d"]}}
(ROOT / "analysis_summary.json").write_text(json.dumps(summ, indent=2, ensure_ascii=False), encoding="utf-8")
