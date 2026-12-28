# -*- coding: utf-8 -*-
import numpy as np, torch
from run_tess import *
from models_tess import FNO1dTransit, CNN1dTransit

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
meta = d["meta"]
depth = np.log10(np.clip(meta.depth_ppm.values, 10, None) / 1e6).astype(np.float32)
dur = np.log(meta.dur_h.values.astype(np.float32))
md, sd = depth[tr].mean(), depth[tr].std() + 1e-6
mu_, su_ = dur[tr].mean(), dur[tr].std() + 1e-6

def load(cls, kw, path):
    kw = dict(kw); kw["aux_dim"] = ds["aux_dim"]
    m = cls(**kw).to(DEVICE); m.load_state_dict(torch.load(path, map_location=DEVICE)); m.eval(); return m

for nm, m in [("FNO1d", load(FNO1dTransit, dict(in_ch=4, width=48, modes=32, depth=4, local_k=5, residual=True, film=False), "ckpt_FNO_k5_nofilm.pt")),
              ("CNN1d", load(CNN1dTransit, dict(in_ch=4), "ckpt_CNN.pt"))]:
    with torch.no_grad():
        cls, seq, reg = m(ds["X"][te].to(DEVICE), ds["mask"][te].to(DEVICE), ds["aux"][te].to(DEVICE))
    reg = reg.cpu().numpy()
    pd_ = reg[:, 0] * sd + md; pt_ = reg[:, 1] * su_ + mu_
    for tname, pred, true in [("log10 depth", pd_, depth[te]), ("log duration", pt_, dur[te])]:
        r = np.corrcoef(pred, true)[0, 1]; r2 = 1 - np.sum((pred - true) ** 2) / np.sum((true - true.mean()) ** 2)
        print(f"{nm} {tname}: r={r:.3f} R2={r2:.3f}")
    # duration relative error, depth multiplicative factor
    print(f"{nm} median |dur rel err| = {np.median(np.abs(np.exp(pt_ - dur[te]) - 1))*100:.1f}% | depth factor med={np.median(10**(pd_ - depth[te])):.2f}")
