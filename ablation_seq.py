# -*- coding: utf-8 -*-
"""Абляция: только кривая блеска (aux-признаки занулены) — FNO vs CNN vs GBDT-shape."""
import json, time, torch
torch.set_num_threads(4)
from run_tess import *
from models_tess import FNO1dTransit, CNN1dTransit

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
ds["aux"] = torch.zeros_like(ds["aux"])   # без метаданных
out = {}
for nm, cls, kw, seeds in [
    ("FNO1d-noaux", FNO1dTransit, dict(in_ch=4, width=48, modes=32, depth=4, local_k=5, residual=True, film=False), [42, 43]),
    ("CNN1d-noaux", CNN1dTransit, dict(in_ch=4), [42, 43]),
]:
    kw = dict(kw); kw["aux_dim"] = ds["aux_dim"]; ps = []; sm = []
    for seed in seeds:
        m, info = train_model(f"{nm}-s{seed}", cls, kw, ds, tr, va, d["y"], epochs=45, seed=seed,
                              patience=14, aux_drop=0.0, verbose=False)
        met, p, seq = evaluate(m, ds, te, d["y"], d["ym"], d["xm"])
        ps.append(p); sm.append(met)
        print(nm, seed, round(met["auc"], 3), round(met["dice"], 3), info["best_epoch"], flush=True)
    ens = clf_metrics(d["y"][te], np.mean(ps, 0))
    out[nm] = {"ensemble": ens, "seeds": sm}
    print("RESULT", nm, {k: round(v, 3) for k, v in ens.items()}, flush=True)
(ROOT / "ablation_seq.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
