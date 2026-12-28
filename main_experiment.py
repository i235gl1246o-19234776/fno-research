# -*- coding: utf-8 -*-
"""Главный сравнительный эксперимент: FNO1d vs GBDT/CNN/BiLSTM/Transformer/MLP на TESS TOI (900 кривых)."""
import json, time, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from run_tess import *
from models_tess import FNO1dTransit, CNN1dTransit, LSTMTransit, TransformerTransit, MLPTransit

d = load_data(); tr, va, te = stratified_split(d["y"])
a_raw, a_norm, med, mu, sd = fit_aux(tr, d["aux_raw"])
ds = make_tensors(d, tr, d["aux_raw"])
np.savez(DATA / "split.npz", tr=tr, va=va, te=te)

out = {"settings": {"n_total": int(len(d["y"])), "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                    "test_pos": int(d["y"][te].sum())}, "baselines": {}, "deep": {}}
preds = {}

# ---------------- GBDT baselines (3 seeds averaged) ----------------
SF = shape_feature_matrix(d)
metas = {"GBDT-aux": a_raw, "GBDT-shape": SF, "GBDT-aux+shape": np.hstack([a_raw, SF])}
for nm, Feat in metas.items():
    ps = []
    for seed in (0, 1, 2):
        p, _ = gbdt_predict(Feat[tr], d["y"][tr], Feat[te], seed=seed)
        ps.append(p)
    p = np.mean(ps, 0)
    m = clf_metrics(d["y"][te], p)
    out["baselines"][nm] = m; preds[nm] = p
    print("GBDT", nm, {k: round(v, 3) for k, v in m.items()}, flush=True)

# ---------------- deep models ----------------
configs = {
    "FNO1d": dict(cls=FNO1dTransit, kw=dict(in_ch=4, width=48, modes=32, depth=4, local_k=5, residual=True, film=False),
                  epochs=55, seeds=[42, 43, 44], patience=12, lr=1e-3),
    "CNN1d": dict(cls=CNN1dTransit, kw=dict(in_ch=4), epochs=55, seeds=[42, 43, 44], patience=14, lr=1e-3),
    "BiLSTM": dict(cls=LSTMTransit, kw=dict(in_ch=4, hidden=48), epochs=42, seeds=[42, 43], patience=12, lr=1e-3),
    "Transformer": dict(cls=TransformerTransit, kw=dict(in_ch=4, d_model=48, nhead=4, layers=2, L=512),
                        epochs=32, seeds=[42, 43], patience=10, lr=1e-3),
    "MLP": dict(cls=MLPTransit, kw=dict(in_ch=4, L=512), epochs=30, seeds=[42], patience=10, lr=1e-3),
}
only = sys.argv[1:] if len(sys.argv) > 1 else list(configs)
for nm in only:
    c = configs[nm]; kw = dict(c["kw"]); kw["aux_dim"] = ds["aux_dim"]
    seed_metrics, seed_preds = [], []
    t0 = time.time()
    for seed in c["seeds"]:
        ts = time.time()
        m, info = train_model(f"{nm}-s{seed}", c["cls"], kw, ds, tr, va, d["y"], epochs=c["epochs"],
                              seed=seed, patience=c["patience"], lr=c["lr"], verbose=False, aux_drop=0.0)
        met, p, seq = evaluate(m, ds, te, d["y"], d["ym"], d["xm"])
        met.update(info); met["seed"] = seed; met["time_s"] = round(time.time() - ts, 1)
        seed_metrics.append(met); seed_preds.append(p)
        print(f"  {nm} seed{seed}: AUC={met['auc']:.3f} AP={met['ap']:.3f} F1={met['f1']:.3f} Dice={met['dice']:.3f} "
              f"ep={met['best_epoch']} t={met['time_s']}s", flush=True)
    p_ens = np.mean(seed_preds, 0)
    m_ens = clf_metrics(d["y"][te], p_ens)
    out["deep"][nm] = {"seeds": seed_metrics, "ensemble": m_ens,
                       "n_params": seed_metrics[0]["n_params"],
                       "time_total_s": round(time.time() - t0, 1),
                       "seed_auc_mean": float(np.mean([s["auc"] for s in seed_metrics])),
                       "seed_auc_std": float(np.std([s["auc"] for s in seed_metrics]))}
    preds[nm] = p_ens
    print("RESULT", nm, "ens", {k: round(v, 3) for k, v in m_ens.items()},
          "seed AUC %.3f±%.3f" % (out["deep"][nm]["seed_auc_mean"], out["deep"][nm]["seed_auc_std"]), flush=True)
    (ROOT / "main_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez(DATA / "test_preds_main.npz", y_test=d["y"][te], **preds)
print("ALL DONE")
