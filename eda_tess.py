# -*- coding: utf-8 -*-
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).parent
d = np.load(ROOT / "data" / "dataset_raw.npz")
meta = pd.read_csv(ROOT / "data" / "dataset_meta.csv")
X = d["X_flux"]; M = d["X_mask"]; Y = d["Y_mask"]
print(X.shape, M.shape, Y.shape, d["aux_names"], "coverage", X.shape[1])

idx = np.r_[np.where(meta.label == 1)[0][:8], np.where(meta.label == 0)[0][:8]]
fig, axes = plt.subplots(4, 4, figsize=(16, 9))
for ax, i in zip(axes.ravel(), idx):
    ax.plot(X[i], lw=0.7, color="k")
    ax.fill_between(np.arange(512), -30, -26, where=Y[i] > 0, color="orange", alpha=0.7)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_title(f"lab={meta.label[i]} P={meta.period[i]:.2f}d dur={meta.dur_h[i]:.1f}h snr={meta.snr[i]:.0f}", fontsize=8)
    ax.set_ylim(-30, 15)
fig.tight_layout(); fig.savefig(ROOT / "out_tess_examples.png", dpi=90)
print("saved")

# ------------------- feature engineering + quick GBDT check -------------------
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score

phi = (np.arange(512) + 0.5) / 512 - 0.5
aux_names = [str(s) for s in d["aux_names"]]
aux = d["aux"]
F = np.hstack([aux, meta[["coverage", "snr", "sigma"]].values])
names = aux_names + ["coverage", "snr", "sigma"]
extra = []
for i in range(len(meta)):
    y = Y[i]; x = X[i]; h = y > 0
    dur_bins = max(1, int(h.sum()))
    # phase-profile: mean deficit in bands relative to transit window
    half = 0.5 * (meta.dur_h[i] / 24.0 / meta.period[i])
    def band(a, b):
        m = (np.abs(phi) >= a * half) & (np.abs(phi) < b * half) & (M[i] > 0)
        return -x[m].mean() if m.sum() else 0.0
    c = band(0, 0.35); m1 = band(0.35, 0.7); w = band(0.7, 1.0); out = band(1.5, 3.0)
    core_ratio = c / max(m1, 1e-3); wing_ratio = w / max(m1, 1e-3)
    # secondary eclipse depth at phase 0.5
    sec = ((np.abs(np.abs(phi) - 0.5) < half) & (M[i] > 0)).mean()
    sec_m = (np.abs(np.abs(phi) - 0.5) < half) & (M[i] > 0)
    sec_depth = -x[sec_m].mean() if sec_m.sum() else 0.0
    # V-shape: depth at center vs half-width
    inner = (np.abs(phi) < 0.25 * half) & (M[i] > 0)
    outer = (np.abs(phi) > 0.6 * half) & (np.abs(phi) < 0.9 * half) & (M[i] > 0)
    v_ratio = (-x[inner].mean()) / max(-x[outer].mean(), 1e-3) if inner.sum() and outer.sum() else 0
    # asymmetry left/right
    left = (phi < 0) & (phi > -half) & (M[i] > 0); right = (phi > 0) & (phi < half) & (M[i] > 0)
    asym = (-x[left].mean() + x[right].mean()) if left.sum() and right.sum() else 0
    extra.append([core_ratio, wing_ratio, sec_depth, v_ratio, asym, out])
extra = np.array(extra)
F = np.hstack([F, extra])
names = names + ["core_ratio", "wing_ratio", "sec_depth", "v_ratio", "asym", "out"]
print("features", F.shape, "nan", np.isnan(F).sum())
ok = np.isfinite(F).all(1)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
y = meta.label.values
cv = StratifiedKFold(5, shuffle=True, random_state=0)
p = cross_val_predict(clf, F[ok], y[ok], cv=cv, method="predict_proba")[:, 1]
print("GBDT (shape features) AUC=%.3f AP=%.3f" % (roc_auc_score(y[ok], p), average_precision_score(y[ok], p)))
clf.fit(F[ok], y[ok])
imp = pd.Series(clf.feature_importances_ if hasattr(clf, "feature_importances_") else np.nan, index=names)
print(imp.sort_values(ascending=False).head(12).to_string() if hasattr(clf, "feature_importances_") else "no imp")
