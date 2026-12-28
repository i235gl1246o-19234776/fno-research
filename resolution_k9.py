# -*- coding: utf-8 -*-
"""Резолюционный тест для финального FNO (local_k=9), обучение на 256 бинах относительного потока."""
import json, time, torch
torch.set_num_threads(8)
from run_tess import *
from models_tess import FNO1dTransit
from tess_extra import rel_tensors

torch.manual_seed(0); np.random.seed(0)
d = load_data(); tr, va, te = stratified_split(d["y"])
ds_tr = rel_tensors(256, zero_aux=True)
kw = dict(in_ch=4, width=32, modes=32, depth=4, aux_dim=10, local_k=9, residual=True, film=False)
t0 = time.time()
m, info = train_model("FNO_k9_L256", FNO1dTransit, kw, ds_tr, tr, va, d["y"], epochs=50, seq_w=1.0,
                      patience=15, augment=False, verbose=True)
row = {"train_L": 256, "n_params": info["n_params"], "best_val_auc": info["best_val_auc"]}
for L in (256, 512, 1024):
    ds = rel_tensors(L, zero_aux=True)
    p, seq, _ = predict_model(m, ds, te)
    met = clf_metrics(d["y"][te], p); sm = seq_metrics(seq, ds["ym"].numpy()[te], ds["mask"].numpy()[te])
    met.update(sm); row[f"L{L}"] = met
    print(f"FNO_k9 train256 -> L={L}: AUC={met['auc']:.3f} AP={met['ap']:.3f} Dice={met['dice']:.3f}", flush=True)
(ROOT / "resolution_k9.json").write_text(json.dumps({"FNO_train256": row}, indent=2), encoding="utf-8")
