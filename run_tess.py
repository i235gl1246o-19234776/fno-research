# -*- coding: utf-8 -*-
"""Общий код: загрузка данных TESS TOI, признаки, метрики, обучение."""
import json, time, math, copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).parent
DATA = ROOT / "data"
N_BINS = 512
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data():
    d = np.load(DATA / "dataset_raw.npz", allow_pickle=True)
    meta = pd.read_csv(DATA / "dataset_meta.csv")
    xf = d["X_flux"].astype(np.float32)
    xm = d["X_mask"].astype(np.float32)
    ym = d["Y_mask"].astype(np.float32)
    aux_raw = d["aux"].astype(np.float32)
    aux_names = [str(s) for s in d["aux_names"]]
    y = meta.label.values.astype(np.float32)
    N, L = xf.shape
    phi = (np.arange(L) + 0.5) / L - 0.5
    ph = np.stack([np.sin(2 * np.pi * phi), np.cos(2 * np.pi * phi)], 0).astype(np.float32)
    ph = np.broadcast_to(ph[None], (N, 2, L))
    X = np.concatenate([xf[:, None], xm[:, None], ph], axis=1).astype(np.float32)  # (N,4,L)
    return dict(X=X, xf=xf, xm=xm, ym=ym, aux_raw=aux_raw, aux_names=aux_names, y=y, meta=meta, meta_df=meta)


def aux_with_flags(aux_raw):
    miss = np.isnan(aux_raw[:, 3:6]).astype(np.float32)   # teff, logg, rad
    return np.concatenate([aux_raw, miss], axis=1)


def fit_aux(train_idx, aux_raw):
    a = aux_with_flags(aux_raw)
    med = np.nanmedian(a[train_idx], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    a2 = np.where(np.isfinite(a), a, med[None])
    mu = a2[train_idx].mean(0); sd = a2[train_idx].std(0) + 1e-6
    a3 = (a2 - mu) / sd
    return a, a3.astype(np.float32), med, mu, sd


def stratified_split(y, train=0.7, val=0.15, seed=SEED):
    rng = np.random.RandomState(seed)
    idx_tr, idx_va, idx_te = [], [], []
    for c in [0, 1]:
        ids = np.where(y == c)[0]
        rng.shuffle(ids)
        n = len(ids); n_tr = int(n * train); n_va = int(n * val)
        idx_tr += ids[:n_tr].tolist(); idx_va += ids[n_tr:n_tr + n_va].tolist(); idx_te += ids[n_tr + n_va:].tolist()
    return np.array(idx_tr), np.array(idx_va), np.array(idx_te)


def clf_metrics(y_true, p, thr=0.5):
    y = np.asarray(y_true).astype(int); p = np.asarray(p)
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
    ap = average_precision_score(y, p) if len(np.unique(y)) > 1 else np.nan
    pred = (p >= thr).astype(int)
    return dict(auc=float(auc), ap=float(ap), acc=float(accuracy_score(y, pred)),
                f1=float(f1_score(y, pred)), brier=float(np.mean((p - y) ** 2)))


# ---------------- feature engineering for classical baselines ----------------
def shape_feature_matrix(d):
    xf, xm, ym = d["xf"], d["xm"], d["ym"]
    meta = d["meta"]
    phi = (np.arange(N_BINS) + 0.5) / N_BINS - 0.5
    feats = []
    for i in range(len(meta)):
        x = xf[i]; m = xm[i] > 0; half = 0.5 * meta.dur_h[i] / 24.0 / meta.period[i]
        def band(a, b):
            s = (np.abs(phi) >= a * half) & (np.abs(phi) < b * half) & m
            return float(-x[s].mean()) if s.sum() else 0.0
        c = band(0, 0.35); m1 = band(0.35, 0.7); w = band(0.7, 1.0); out = band(1.5, 3.0)
        core = c / max(m1, 1e-3); wing = w / max(m1, 1e-3)
        secm = (np.abs(np.abs(phi) - 0.5) < half) & m
        sec = float(-x[secm].mean()) if secm.sum() else 0.0
        inn = (np.abs(phi) < 0.25 * half) & m
        outr = (np.abs(phi) > 0.6 * half) & (np.abs(phi) < 0.9 * half) & m
        v = float((-x[inn].mean()) / max(-x[outr].mean(), 1e-3)) if inn.sum() and outr.sum() else 0.0
        left = (phi < 0) & (phi > -half) & m; right = (phi > 0) & (phi < half) & m
        asym = float(-x[left].mean() + x[right].mean()) if left.sum() and right.sum() else 0.0
        # odd-even difference using raw phase: compute depth at primary and secondary
        sec_vs = sec / max(c, 1e-3)
        in_has = float((ym[i] * xm[i]).sum()); tr_frac = in_has / max(1.0, float(ym[i].sum()))
        feats.append([core, wing, sec, sec_vs, v, asym, in_has, tr_frac, out, c])
    return np.array(feats, dtype=np.float64)


def gbdt_predict(Ftr, ytr, Fte, max_iter=400, lr=0.04, seed=0):
    clf = HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=lr, max_leaf_nodes=15,
                                         min_samples_leaf=10, l2_regularization=1.0, random_state=seed)
    clf.fit(Ftr, ytr.astype(int))
    return clf.predict_proba(Fte)[:, 1], clf


# ---------------- deep model training ----------------
def make_tensors(d, train_idx, aux_raw):
    a_raw, a_norm, med, mu, sd = fit_aux(train_idx, aux_raw)
    X = torch.from_numpy(d["X"]); mask = torch.from_numpy(d["xm"]); ym = torch.from_numpy(d["ym"])
    aux = torch.from_numpy(a_norm); y = torch.from_numpy(d["y"])
    # regression targets
    depth = np.log10(np.clip(d["meta"].depth_ppm.values, 10, None) / 1e6).astype(np.float32)
    dur = np.log(d["meta"].dur_h.values.astype(np.float32))
    def stdz(v):
        m = v[train_idx].mean(); s = v[train_idx].std() + 1e-6
        return torch.from_numpy(((v - m) / s).astype(np.float32))
    return dict(X=X, mask=mask, ym=ym, aux=aux, y=y, reg=torch.stack([stdz(depth), stdz(dur)], 1), aux_dim=a_norm.shape[1])


def loss_fn(model, batch, seq_w=1.0, reg_w=0.05, dice_w=1.0):
    X, mask, ym, aux, y, reg = [b.to(DEVICE) for b in batch]
    cls_logit, seq_logit, reg_pred = model(X, mask, aux)
    l_cls = F.binary_cross_entropy_with_logits(cls_logit, y)
    # masked sequence BCE
    bce = F.binary_cross_entropy_with_logits(seq_logit, ym, reduction="none")
    w = mask
    l_bce = (bce * w).sum() / w.sum().clamp(min=1.0)
    p = torch.sigmoid(seq_logit) * w
    t = ym * w
    inter = (p * t).sum()
    l_dice = 1.0 - (2 * inter + 1.0) / (p.sum() + t.sum() + 1.0)
    l_reg = F.smooth_l1_loss(reg_pred, reg)
    loss = l_cls + seq_w * (l_bce + dice_w * l_dice) + reg_w * l_reg
    return loss, (l_cls.item(), l_bce.item(), l_dice.item())


@torch.no_grad()
def predict_model(model, ds, idx, bs=64):
    model.eval()
    outs = []
    for s in range(0, len(idx), bs):
        i = idx[s:s + bs]
        X = ds["X"][i].to(DEVICE); mask = ds["mask"][i].to(DEVICE); aux = ds["aux"][i].to(DEVICE)
        cls_logit, seq_logit, reg_pred = model(X, mask, aux)
        outs.append((torch.sigmoid(cls_logit).cpu().numpy(), torch.sigmoid(seq_logit).cpu().numpy(),
                     reg_pred.cpu().numpy()))
    return (np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs]),
            np.concatenate([o[2] for o in outs]))


def seq_metrics(pred_mask, true_mask, valid_mask, thr=0.5):
    pm = (pred_mask > thr).astype(np.float32) * valid_mask
    tm = true_mask * valid_mask
    has = tm.sum(1) > 2
    if has.sum() == 0:
        return dict(dice=np.nan, iou=np.nan)
    inter = (pm * tm).sum(1); ps = pm.sum(1); ts = tm.sum(1)
    dice = (2 * inter + 1e-6) / (ps + ts + 1e-6)
    iou = (inter + 1e-6) / (ps + ts - inter + 1e-6)
    return dict(dice=float(dice[has].mean()), iou=float(iou[has].mean()))


def evaluate(model, ds, idx, y_all, ym_np, xm_np):
    p, seq, reg = predict_model(model, ds, idx)
    m = clf_metrics(y_all[idx], p)
    sm = seq_metrics(seq, ym_np[idx], xm_np[idx])
    m.update(sm)
    return m, p, seq


def augment_batch(X, mask, aux, rng, noise_max=0.4, drop_prob=0.05, aux_drop=0.5):
    B = X.shape[0]
    if noise_max > 0:
        sig = torch.from_numpy(rng.uniform(0, noise_max, (B, 1, 1)).astype(np.float32))
        X = X.clone()
        X[:, 0:1] = X[:, 0:1] + sig * torch.randn_like(X[:, 0:1])
    if drop_prob > 0:
        keep = torch.from_numpy((rng.rand(B, X.shape[-1], 1) > drop_prob).astype(np.float32))  # (B,L,1)
        keep = keep.permute(0, 2, 1)
        mask = mask * keep[:, 0]
        X = X.clone(); X[:, 0:1] = X[:, 0:1] * keep; X[:, 1:2] = X[:, 1:2] * keep
    if aux_drop > 0:
        keep_a = torch.from_numpy((rng.rand(B, 1) > aux_drop).astype(np.float32))
        aux = aux * keep_a
    return X, mask, aux


@torch.no_grad()
def eval_loss(model, ds, idx, bs=64):
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(idx), bs):
        i = idx[s:s + bs]
        batch = (ds["X"][i], ds["mask"][i], ds["ym"][i], ds["aux"][i], ds["y"][i], ds["reg"][i])
        loss, _ = loss_fn(model, batch)
        tot += loss.item() * len(i); n += len(i)
    return tot / max(1, n)


def train_model(name, ModelCls, model_kwargs, ds, tr_idx, va_idx, y_all, epochs=40, bs=32, lr=1e-3,
                seed=SEED, seq_w=1.0, reg_w=0.05, verbose=False, patience=15, wd=1e-3,
                augment=True, noise_max=0.4, drop_prob=0.05, aux_drop=0.0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = ModelCls(**model_kwargs).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_loss, best_state, best_ep, best_auc = 1e9, None, -1, 0.0
    rng = np.random.RandomState(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), bs):
            i = perm[s:s + bs]
            X, mask, aux = ds["X"][i], ds["mask"][i], ds["aux"][i]
            if augment:
                X, mask, aux = augment_batch(X, mask, aux, rng, noise_max=noise_max, drop_prob=drop_prob, aux_drop=aux_drop)
            batch = (X, mask, ds["ym"][i], aux, ds["y"][i], ds["reg"][i])
            opt.zero_grad()
            loss, parts = loss_fn(model, batch, seq_w=seq_w, reg_w=reg_w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        vloss = eval_loss(model, ds, va_idx)
        p_va, _, _ = predict_model(model, ds, va_idx)
        auc = roc_auc_score(y_all[va_idx].astype(int), p_va)
        if vloss < best_loss:
            best_loss = vloss; best_ep = ep; best_auc = auc
            best_state = copy.deepcopy(model.state_dict())
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"  {name} ep{ep:02d} loss={loss.item():.3f} val_loss={vloss:.3f} val_auc={auc:.4f} best_loss={best_loss:.3f}@{best_ep}")
        if ep - best_ep >= patience:
            break
    model.load_state_dict(best_state)
    return model, dict(best_val_loss=float(best_loss), best_val_auc=float(best_auc), best_epoch=int(best_ep),
                       n_params=int(sum(p.numel() for p in model.parameters())))


if __name__ == "__main__":
    import sys
    from models_tess import MODEL_REGISTRY
    which = sys.argv[1] if len(sys.argv) > 1 else "quick"
    d = load_data()
    tr, va, te = stratified_split(d["y"])
    print("split", len(tr), len(va), len(te), "pos:", [int(d["y"][x].sum()) for x in (tr, va, te)])
    a_raw, a_norm, med, mu, sd = fit_aux(tr, d["aux_raw"])
    SF = shape_feature_matrix(d)
    # GBDT baselines
    res = {}
    for nm, Feat in [("GBDT-aux", a_raw), ("GBDT-shape", SF), ("GBDT-aux+shape", np.hstack([a_raw, SF]))]:
        p, clf = gbdt_predict(Feat[tr], d["y"][tr], Feat[te])
        res[nm] = clf_metrics(d["y"][te], p)
        print(nm, {k: round(v, 3) for k, v in res[nm].items()})
    if which == "quick":
        names = ["FNO1d", "CNN1d"]
        epochs = {"FNO1d": 30, "CNN1d": 40}
    else:
        names = ["FNO1d", "CNN1d", "BiLSTM", "Transformer", "MLP"]
        epochs = {"FNO1d": 60, "CNN1d": 60, "BiLSTM": 50, "Transformer": 30, "MLP": 30}
    ds = make_tensors(d, tr, d["aux_raw"])
    for nm in names:
        cls = MODEL_REGISTRY[nm]
        kw = dict(aux_dim=ds["aux_dim"])
        if nm == "FNO1d":
            kw.update(width=48, modes=32, depth=4, local_k=5)
        if nm == "MLP":
            kw.update(L=N_BINS)
        if nm == "Transformer":
            kw.update(L=N_BINS)
        t0 = time.time()
        m, info = train_model(nm, cls, kw, ds, tr, va, d["y"], epochs=epochs[nm], verbose=True)
        met, p, seq = evaluate(m, ds, te, d["y"], d["ym"], d["xm"])
        met.update(info); met["train_time_s"] = round(time.time() - t0, 1)
        res[nm] = met
        print(nm, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in met.items()}, flush=True)
        torch.save(m.state_dict(), ROOT / f"ckpt_{nm}.pt")
    (ROOT / "results_quick.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
