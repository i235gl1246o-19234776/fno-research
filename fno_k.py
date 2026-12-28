# -*- coding: utf-8 -*-
import json, time, torch, sys
torch.set_num_threads(6)
from run_tess import *
from models_tess import FNO1dTransit

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
out = {}
for nm, kw in [("k15", dict(in_ch=4, width=48, modes=32, depth=4, local_k=15, residual=True, film=False)),
               ("k9", dict(in_ch=4, width=48, modes=32, depth=4, local_k=9, residual=True, film=False))]:
    kw = dict(kw); kw["aux_dim"] = ds["aux_dim"]
    m, info = train_model(nm, FNO1dTransit, kw, ds, tr, va, d["y"], epochs=55, seed=42, patience=12, aux_drop=0.0, verbose=False)
    met, p, seq = evaluate(m, ds, te, d["y"], d["ym"], d["xm"])
    out[nm] = {**met, **info}
    print("RESULT", nm, {k: round(v, 3) for k, v in met.items() if k in ("auc", "ap", "f1", "dice", "iou")}, info["best_epoch"], flush=True)
    torch.save(m.state_dict(), ROOT / f"ckpt_FNO_{nm}.pt")
(ROOT / "fno_k.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
