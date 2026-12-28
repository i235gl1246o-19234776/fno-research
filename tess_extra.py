# -*- coding: utf-8 -*-
"""Загрузка вариантов датасета (разное число фазовых бинов, отн. поток) и утилиты тестов устойчивости."""
import numpy as np, pandas as pd, torch
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def load_meta():
    meta = pd.read_csv(DATA / "dataset_meta.csv")
    return meta


def rel_tensors(n_bins, zero_aux=True, seed_split_indices=None):
    """X: (N,4,L) [flux% , mask, sin, cos]; aux либо нули (проверка только кривой), либо нормализованные aux."""
    d = np.load(DATA / f"dataset_rel{n_bins}.npz")
    meta = load_meta()
    xf = d["X_flux"].astype(np.float32); xm = d["X_mask"].astype(np.float32); ym = d["Y_mask"].astype(np.float32)
    N, L = xf.shape
    assert N == len(meta), (N, len(meta))
    phi = (np.arange(L) + 0.5) / L - 0.5
    ph = np.stack([np.sin(2 * np.pi * phi), np.cos(2 * np.pi * phi)], 0).astype(np.float32)
    ph = np.broadcast_to(ph[None], (N, 2, L))
    X = np.concatenate([xf[:, None], xm[:, None], ph], axis=1).astype(np.float32)
    aux_dim = 10
    if zero_aux:
        aux = np.zeros((N, aux_dim), np.float32)
    else:
        a = np.load(DATA / "dataset_raw.npz")["aux"].astype(np.float32)
        miss = np.isnan(a[:, 3:6]).astype(np.float32)
        a = np.concatenate([a, miss], 1)
        med = np.nanmedian(a, axis=0); a = np.where(np.isfinite(a), a, med)
        aux = ((a - a.mean(0)) / (a.std(0) + 1e-6)).astype(np.float32)
    y = meta.label.values.astype(np.float32)
    depth = np.log10(np.clip(meta.depth_ppm.values, 10, None) / 1e6).astype(np.float32)
    dur = np.log(meta.dur_h.values.astype(np.float32))
    reg = np.stack([(depth - depth.mean()) / (depth.std() + 1e-6), (dur - dur.mean()) / (dur.std() + 1e-6)], 1).astype(np.float32)
    return dict(X=torch.from_numpy(X), mask=torch.from_numpy(xm), ym=torch.from_numpy(ym),
                aux=torch.from_numpy(aux), y=torch.from_numpy(y), reg=torch.from_numpy(reg), aux_dim=aux_dim)


def corrupt_eval(model, ds, idx, kind, level, seed=0, y_all=None):
    """Оценка при шуме/пропусках. Возвращает p (N_idx,)."""
    from run_tess import predict_model
    rng = np.random.RandomState(seed)
    ds2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ds.items()}
    if kind == "noise":
        ds2["X"][:, 0, :] = ds2["X"][:, 0, :] + level * torch.from_numpy(rng.randn(*ds2["X"][:, 0, :].shape).astype(np.float32))
    elif kind == "gaps":
        N, L = ds2["mask"].shape
        keep = torch.from_numpy((rng.rand(N, L) > level).astype(np.float32))
        ds2["mask"] = ds2["mask"] * keep
        ds2["X"][:, 0, :] *= keep
        ds2["X"][:, 1, :] *= keep
    elif kind == "clean":
        pass
    p, seq, _ = predict_model(model, ds2, idx)
    return p, seq
