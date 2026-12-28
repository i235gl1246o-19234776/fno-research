# -*- coding: utf-8 -*-
"""Тест дискретизационной инвариантности: обучение на L=256 (или 512), тест на 256/512/1024 бинах."""
import json, time, sys
import numpy as np, torch
from run_tess import load_data, stratified_split, train_model, predict_model, clf_metrics, seq_metrics, ROOT
from models_tess import FNO1dTransit, CNN1dTransit
from tess_extra import rel_tensors

d = load_data(); tr, va, te = stratified_split(d["y"])
results = {}
import os
train_L = int(sys.argv[1]) if len(sys.argv) > 1 else 256
models = sys.argv[2:] if len(sys.argv) > 2 else ["FNO", "CNN"]
ds_tr = rel_tensors(train_L, zero_aux=True)
for nm in models:
    if nm == "FNO":
        kw = dict(in_ch=4, width=32, modes=32, depth=4, aux_dim=10, local_k=5, residual=True, film=False)
        cls = FNO1dTransit
    else:
        kw = dict(in_ch=4, aux_dim=10)
        cls = CNN1dTransit
    t0 = time.time()
    m, info = train_model(f"{nm}_L{train_L}", cls, kw, ds_tr, tr, va, d["y"], epochs=50, seq_w=1.0,
                          patience=15, augment=False, verbose=True)
    print("trained", nm, train_L, info, round(time.time() - t0, 1), flush=True)
    row = dict(train_L=train_L, n_params=info["n_params"], best_val_auc=info["best_val_auc"])
    for L in (256, 512, 1024):
        ds = rel_tensors(L, zero_aux=True)
        p, seq, _ = predict_model(m, ds, te)
        met = clf_metrics(d["y"][te], p)
        sm = seq_metrics(seq, ds["ym"].numpy()[te], ds["mask"].numpy()[te])
        met.update(sm); row[f"L{L}"] = met
        print(f"  {nm} train{train_L} -> test L={L}: AUC={met['auc']:.3f} AP={met['ap']:.3f} Dice={met['dice']:.3f}", flush=True)
    results[f"{nm}_train{train_L}"] = row
    torch.save(m.state_dict(), ROOT / f"ckpt_res_{nm}_{train_L}.pt")
(ROOT / f"resolution_{train_L}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("DONE", results)
