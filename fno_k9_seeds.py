# -*- coding: utf-8 -*-
"""FNO1d с локальной веткой k=9: 3 сида, ансамбль, сохранение предсказаний."""
import json, time, torch
torch.set_num_threads(8)
from run_tess import *
from models_tess import FNO1dTransit

d = load_data(); tr, va, te = stratified_split(d["y"]); ds = make_tensors(d, tr, d["aux_raw"])
kw = dict(in_ch=4, width=48, modes=32, depth=4, local_k=9, residual=True, film=False, aux_dim=ds["aux_dim"])
out = {"seeds": [], "config": {k: v for k, v in kw.items()}}
ps = {}
# seed 42 из уже сохранённого чекпоинта
m = FNO1dTransit(**kw).to(DEVICE); m.load_state_dict(torch.load(ROOT / "ckpt_FNO_k9.pt", map_location=DEVICE)); m.eval()
met, p, seq = evaluate(m, ds, te, d["y"], d["ym"], d["xm"]); met["seed"] = 42
out["seeds"].append(met); ps[42] = p
print("seed42", {k: round(met[k], 3) for k in ("auc", "ap", "f1", "dice")}, flush=True)
for seed in (43, 44):
    t0 = time.time()
    m, info = train_model(f"FNO_k9_s{seed}", FNO1dTransit, kw, ds, tr, va, d["y"], epochs=55, seed=seed,
                          patience=12, aux_drop=0.0, verbose=False)
    met, p, seq = evaluate(m, ds, te, d["y"], d["ym"], d["xm"]); met.update(info); met["seed"] = seed
    out["seeds"].append(met); ps[seed] = p
    torch.save(m.state_dict(), ROOT / f"ckpt_FNO_k9_s{seed}.pt")
    print("seed", seed, {k: round(met[k], 3) for k in ("auc", "ap", "f1", "dice")}, info["best_epoch"], flush=True)
p_ens = np.mean(list(ps.values()), 0)
out["ensemble"] = clf_metrics(d["y"][te], p_ens)
out["seed_auc_mean"] = float(np.mean([s["auc"] for s in out["seeds"]])); out["seed_auc_std"] = float(np.std([s["auc"] for s in out["seeds"]]))
out["n_params"] = int(sum(p.numel() for p in m.parameters()))
np.savez(DATA / "test_preds_k9.npz", y_test=d["y"][te], seed42=ps[42], seed43=ps[43], seed44=ps[44], ensemble=p_ens)
(ROOT / "fno_k9_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print("ENSEMBLE", {k: round(v, 3) for k, v in out["ensemble"].items()}, "seed AUC %.3f±%.3f" % (out["seed_auc_mean"], out["seed_auc_std"]), flush=True)
