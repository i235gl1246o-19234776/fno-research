# -*- coding: utf-8 -*-
"""Устойчивость обученных FNO и CNN к шуму и пропущенным фазовым бинам."""
import json, numpy as np, torch
from run_tess import *
from models_tess import FNO1dTransit, CNN1dTransit
from tess_extra import corrupt_eval

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
y = d["y"]

def load(cls, kw, path):
    kw = dict(kw); kw["aux_dim"] = ds["aux_dim"]
    m = cls(**kw).to(DEVICE); m.load_state_dict(torch.load(path, map_location=DEVICE)); m.eval(); return m

models = {
    "FNO1d": load(FNO1dTransit, dict(width=48, modes=32, depth=4, local_k=5, residual=True, film=False), "ckpt_FNO_k5_nofilm.pt"),
    "CNN1d": load(CNN1dTransit, dict(in_ch=4), "ckpt_CNN.pt"),
}
res = {"noise": {}, "gaps": {}}
for nm, m in models.items():
    res["noise"][nm] = {}
    for lvl in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]:
        aucs = []
        for seed in range(3):
            p, _ = corrupt_eval(m, ds, te, "noise" if lvl > 0 else "clean", lvl, seed=seed, y_all=y)
            aucs.append(clf_metrics(y[te], p)["auc"])
        res["noise"][nm][lvl] = float(np.mean(aucs))
        print(f"{nm} noise {lvl}: AUC {np.mean(aucs):.3f}", flush=True)
    res["gaps"][nm] = {}
    for lvl in [0.0, 0.1, 0.2, 0.4, 0.6]:
        aucs = []
        for seed in range(3):
            p, _ = corrupt_eval(m, ds, te, "gaps" if lvl > 0 else "clean", lvl, seed=seed, y_all=y)
            aucs.append(clf_metrics(y[te], p)["auc"])
        res["gaps"][nm][lvl] = float(np.mean(aucs))
        print(f"{nm} gaps {lvl}: AUC {np.mean(aucs):.3f}", flush=True)
(ROOT / "robustness.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
