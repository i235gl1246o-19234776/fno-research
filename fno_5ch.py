# -*- coding: utf-8 -*-
"""FNO-вариант с дополнительным каналом относительного потока (%) — физический масштаб глубины."""
import json, time, torch
torch.set_num_threads(4)
from run_tess import *
from models_tess import FNO1dTransit

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
rel = np.load(DATA / "dataset_rel512.npz")
xf_rel = np.clip(rel["X_flux"], -50, 10).astype(np.float32)
Xz = d["X"]  # [zflux, mask, sin, cos]
X5 = np.concatenate([Xz[:, 0:1], xf_rel[:, None], Xz[:, 1:2], Xz[:, 2:4]], axis=1).astype(np.float32)
ds["X"] = torch.from_numpy(X5)
print("X shape", ds["X"].shape, "rel stats", xf_rel.min(), xf_rel.max(), np.median(xf_rel))

out = {}
for nm, kw, seeds in [
    ("FNO1d-5ch", dict(in_ch=5, width=48, modes=32, depth=4, local_k=5, residual=True, film=False), [42, 43]),
    ("FNO1d-4ch-k7", None, None),
]:
    if kw is None:
        continue
    kw = dict(kw); kw["aux_dim"] = ds["aux_dim"]; ps = []; sm = []
    for seed in seeds:
        m, info = train_model(f"{nm}-s{seed}", FNO1dTransit, kw, ds, tr, va, d["y"], epochs=55, seed=seed,
                              patience=12, aux_drop=0.0, verbose=False)
        met, p, seq = evaluate(m, ds, te, d["y"], d["ym"], d["xm"])
        ps.append(p); sm.append(met)
        print(nm, seed, {k: round(v, 3) for k, v in met.items() if k in ("auc", "ap", "dice")}, info["best_epoch"], flush=True)
    ens = clf_metrics(d["y"][te], np.mean(ps, 0))
    out[nm] = {"ensemble": ens, "seeds": sm}
    print("RESULT", nm, {k: round(v, 3) for k, v in ens.items()}, flush=True)
(ROOT / "fno_5ch.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
