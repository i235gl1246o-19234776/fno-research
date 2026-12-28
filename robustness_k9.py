# -*- coding: utf-8 -*-
"""Устойчивость FNO1d k=9 (ансамбль 3 сидов) к шуму и пропускам."""
import json, numpy as np, torch
torch.set_num_threads(8)
from run_tess import *
from models_tess import FNO1dTransit

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
kw = dict(in_ch=4, width=48, modes=32, depth=4, local_k=9, residual=True, film=False, aux_dim=ds["aux_dim"])
models = []
for pth in ["ckpt_FNO_k9.pt", "ckpt_FNO_k9_s43.pt", "ckpt_FNO_k9_s44.pt"]:
    m = FNO1dTransit(**kw).to(DEVICE); m.load_state_dict(torch.load(ROOT / pth, map_location=DEVICE)); m.eval(); models.append(m)

def corrupt_pred(kind, level, seed):
    rng = np.random.RandomState(1000 + seed)
    X = ds["X"][te].clone(); mask = ds["mask"][te].clone(); aux = ds["aux"][te]
    if kind == "noise" and level > 0:
        X[:, 0, :] += level * torch.from_numpy(rng.randn(*X[:, 0, :].shape).astype(np.float32))
    if kind == "gaps" and level > 0:
        keep = torch.from_numpy((rng.rand(*mask.shape) > level).astype(np.float32))
        mask = mask * keep; X[:, 0, :] *= keep; X[:, 1, :] *= keep
    ps = []
    with torch.no_grad():
        for m in models:
            cls, _, _ = m(X.to(DEVICE), mask.to(DEVICE), aux.to(DEVICE))
            ps.append(torch.sigmoid(cls).cpu().numpy())
    return np.mean(ps, 0)

res = {"noise": {}, "gaps": {}}
for kind, levels in [("noise", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]), ("gaps", [0.0, 0.1, 0.2, 0.4, 0.6])]:
    for lvl in levels:
        aucs = [clf_metrics(d["y"][te], corrupt_pred(kind, lvl, s))["auc"] for s in range(5)]
        res[kind][str(lvl)] = float(np.mean(aucs))
        print(kind, lvl, round(float(np.mean(aucs)), 3), flush=True)
(ROOT / "robustness_k9.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
