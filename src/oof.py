"""
oof.py
======
E01 yapılandırmasıyla 8 katlı, hasta düzeyinde güvenli out-of-fold (OOF) tahmin hattı.

Tasarım
-------
* Kapsam: E01 birincil eğitim kapsamı (train fold 1–8, kesin pacing hariç, `excluded_ecg_ids` = {12591} hariç).
* OOF turu k (k = 1..8): tahmin kümesi = fold k; eğitim verisi yalnızca kalan 7 fold'dan gelir.
* Erken durdurma: E01 ile aynı kural (izleme MAE, sabır 10, en fazla 60 epoch, ReduceLROnPlateau). Fold 9 OOF'ta
  KULLANILMADIĞINDAN izleme kümesi, 7 fold'un hastalarından sabit tohumla seçilen 1/8'lik hasta-düzeyi iç ayrımdır.
* Normalizasyon (per_lead_dataset) her turun kendi eğitim satırlarından öğrenilir.
* Seed politikası: tüm turlarda model tohumu = 42; iç ayrım tohumu = 1000 + k. (Rapora yazılır.)
* Fold 9: yalnızca eğitim bittikten sonra ÇIKARIM (ikincil analiz); öğrenme/seçim yok. Test fold 10: hiç yüklenmez.
* Checkpoint diske yazılmaz; en iyi ağırlıklar bellekte tutulur, model kimliği olarak ağırlıkların SHA-256 özeti kaydedilir.

Kullanım
--------
    python src/oof.py --dry-run
    python src/oof.py --confirm-training [--out-dir runs/OOF_E01/<zaman>]   # yarım kalan çalıştırmayı sürdürür
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as _dt
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
import train as T  # noqa: E402

ROOT = D.PROJECT_ROOT
BASE_EXPERIMENT = "E01_primary"
MODEL_SEED = 42
INNER_SEED_BASE = 1000
INNER_FRACTION = 1 / 8
OOF_FOLDS = list(range(1, 9))


# ----------------------------------------------------------------------------- plan
def build_plan(store: D.ECGStore, cfg: dict) -> dict:
    """Her tur için (train, monitor, heldout) indisleri; güvenlik koşulları assert edilir."""
    M = store.meta
    sp = T.build_splits(cfg, store)                     # E01 birincil kapsamı (test indisi üretmez)
    scope_train = np.sort(sp["train_idx"])
    fold = M.strat_fold.values; pid = M.patient_id.values
    plan = {"scope_train": scope_train, "rounds": {}}
    for k in OOF_FOLDS:
        held = scope_train[fold[scope_train] == k]
        rest = scope_train[fold[scope_train] != k]
        pats = np.unique(pid[rest])
        rng = np.random.default_rng(INNER_SEED_BASE + k)
        mon_p = set(rng.choice(pats, int(np.ceil(len(pats) * INNER_FRACTION)), replace=False).tolist())
        is_mon = np.array([p in mon_p for p in pid[rest]])
        tr, mon = rest[~is_mon], rest[is_mon]
        # Güvenlik: hasta ayrıklığı ve kapsam
        P = lambda ix: set(pid[ix].tolist())
        assert not P(tr) & P(held) and not P(mon) & P(held) and not P(tr) & P(mon)
        assert set(M.split.values[np.r_[tr, mon, held]]) == {"train"}
        assert set(fold[np.r_[tr, mon]]) == set(OOF_FOLDS) - {k} and set(fold[held]) == {k}
        plan["rounds"][k] = {"train": tr, "monitor": mon, "heldout": held}
    allheld = np.sort(np.concatenate([plan["rounds"][k]["heldout"] for k in OOF_FOLDS]))
    assert np.array_equal(allheld, scope_train), "Her kayıt tam olarak bir kez OOF tahmin almalı"
    excl = {int(e) for e in cfg["data"]["excluded_ecg_ids"]}
    assert not excl & set(M.index.values[scope_train]), "12591 kapsamda olmamalı"
    assert not (M.pacing_class.values[scope_train] == "definite").any()
    return plan


# ----------------------------------------------------------------------------- yardımcılar
def _predict(model, store, idx, stats, d, bs, dev):
    import torch
    model.eval(); ys, ps = [], []
    with torch.no_grad():
        for xb, yb, _ in T.BatchIterator(store, idx, stats, d["window"], d["normalization"], bs, False):
            ps.append(model(torch.from_numpy(xb).to(dev)).float().cpu().numpy()); ys.append(yb)
    return np.concatenate(ys), np.concatenate(ps)


def _weights_sha256(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _save_preds(path, store, idx, y, p, extra: dict):
    M = store.meta
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); cols = list(extra)
        w.writerow(["ecg_id", "patient_id", "strat_fold", "age", "pred"] + cols)
        for j, (i, a, q) in enumerate(zip(idx, y, p)):
            w.writerow([int(M.index.values[i]), int(M.patient_id.values[i]), int(M.strat_fold.values[i]),
                        f"{a:.1f}", f"{q:.4f}"] + [extra[c] for c in cols])


# ----------------------------------------------------------------------------- bir tur
def train_round(k: int, plan: dict, store: D.ECGStore, cfg: dict, out: str) -> dict:
    import torch
    from models import build_model
    d, t, o, r = cfg["data"], cfg["training"], cfg["optim"], cfg["resources"]
    rd = plan["rounds"][k]; os.makedirs(out, exist_ok=False)
    T.set_seed(MODEL_SEED, t["deterministic"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(r["vram_fraction_cap"])
    scope = D.scope_v2(store.meta, d["pacing_policy"], d["subset"], exclude_ids=[int(e) for e in d["excluded_ecg_ids"]])
    stats = D.fit_norm_stats_v2(store, rd["train"], scope, window=d["window"])
    for name in ("train", "monitor", "heldout"):
        np.save(os.path.join(out, f"{name}_idx.npy"), rd[name])
    json.dump(stats, open(os.path.join(out, "norm_stats.json"), "w"), indent=1)

    model = build_model(cfg, out_bias_init=float(store.meta.age.values[rd["train"]].mean())).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=o["scheduler_factor"],
                                                       patience=o["scheduler_patience"], min_lr=o["min_lr"])
    tr_it = T.BatchIterator(store, rd["train"], stats, d["window"], d["normalization"], t["batch_size"], True, MODEL_SEED)
    log = open(os.path.join(out, "epochs.csv"), "w", newline=""); w = csv.writer(log)
    w.writerow(["epoch", "train_l1", "monitor_mae", "lr", "sec", "peak_vram_mb"])
    best, bad, best_ep, best_state = float("inf"), 0, -1, None
    t_start = time.time()
    for ep in range(1, t["max_epochs"] + 1):
        t0 = time.time(); model.train(); tot = n = 0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for xb, yb, _ in tr_it:
            x, y = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.l1_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip_norm"])
            opt.step()
            tot += loss.detach().item() * len(yb); n += len(yb)
        ym, pm = _predict(model, store, rd["monitor"], stats, d, t["batch_size"], dev)
        mae = float(np.abs(pm - ym).mean()); sched.step(mae)
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else 0
        w.writerow([ep, tot / n, mae, opt.param_groups[0]["lr"], round(time.time() - t0, 1), peak]); log.flush()
        if mae < best:
            best, bad, best_ep = mae, 0, ep
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"[OOF k={k}] [{ep:03d}] train L1 {tot/n:.3f} | monitor MAE {mae:.3f} | {peak} MB", flush=True)
        if bad >= t["early_stopping_patience"]:
            break
    log.close()
    model.load_state_dict(best_state)
    yh, ph = _predict(model, store, rd["heldout"], stats, d, t["batch_size"], dev)
    yt, pt = _predict(model, store, rd["train"], stats, d, t["batch_size"], dev)
    # İkincil: fold 9 üzerinde yalnızca ÇIKARIM (öğrenme/seçim yok)
    val_idx = np.sort(T.build_splits(cfg, store)["val_idx"])
    yv, pv = _predict(model, store, val_idx, stats, d, t["batch_size"], dev)
    model_id = _weights_sha256(best_state)
    _save_preds(os.path.join(out, "oof_predictions.csv"), store, rd["heldout"], yh, ph, {"oof_round": k, "model_id": model_id[:16]})
    _save_preds(os.path.join(out, "val_inference.csv"), store, val_idx, yv, pv, {"oof_round": k, "model_id": model_id[:16]})
    summ = {"oof_round": k, "model_seed": MODEL_SEED, "inner_split_seed": INNER_SEED_BASE + k,
            "model_weights_sha256": model_id, "checkpoint_saved": False,
            "n_train": int(len(rd["train"])), "n_monitor": int(len(rd["monitor"])), "n_heldout": int(len(rd["heldout"])),
            "best_epoch": best_ep, "epochs_run": ep, "early_stopped": ep < t["max_epochs"],
            "monitor_mae_best": best, "train_mae_eval": float(np.abs(pt - yt).mean()),
            "heldout_mae": float(np.abs(ph - yh).mean()), "heldout_r": float(np.corrcoef(yh, ph)[0, 1]),
            "heldout_slope": float(np.polyfit(yh, ph, 1)[0]), "heldout_bias": float((ph - yh).mean()),
            "val_inference_mae": float(np.abs(pv - yv).mean()),
            "duration_min": round((time.time() - t_start) / 60, 2)}
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=1)
    del model, opt, best_state
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return summ


# ----------------------------------------------------------------------------- ana akış
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm-training", action="store_true")
    ap.add_argument("--out-dir")
    a = ap.parse_args(argv)
    cfg = T.load_config(BASE_EXPERIMENT)
    store = D.ECGStore()
    plan = build_plan(store, cfg)
    M = store.meta
    rows = []
    for k in OOF_FOLDS:
        rd = plan["rounds"][k]
        rows.append({"k": k, "train": len(rd["train"]), "monitor": len(rd["monitor"]), "heldout": len(rd["heldout"]),
                     "train_patients": len(set(M.patient_id.values[rd["train"]])),
                     "heldout_patients": len(set(M.patient_id.values[rd["heldout"]]))})
    print(json.dumps({"scope_train": int(len(plan["scope_train"])), "rounds": rows}, indent=1))
    if a.dry_run:
        return 0
    if not a.confirm_training:
        raise SystemExit("OOF eğitimi için açık onay gerekir: --confirm-training")
    out = a.out_dir or os.path.join(ROOT, "runs", "OOF_E01", _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    meta = {"base_experiment": BASE_EXPERIMENT, "config": cfg, "model_seed": MODEL_SEED,
            "inner_split": {"fraction_of_patients": INNER_FRACTION, "seed": f"{INNER_SEED_BASE} + k"},
            "folds": OOF_FOLDS, "scope_train_n": int(len(plan["scope_train"])),
            "fold9_usage": "yalnızca eğitim sonrası çıkarım (ikincil analiz); öğrenme/seçim yok",
            "test_fold10": "yüklenmez", "checkpoints": "kaydedilmez; model kimliği = ağırlık SHA-256"}
    mp = os.path.join(out, "oof_plan.json")
    if os.path.exists(mp):
        assert json.load(open(mp, encoding="utf-8"))["scope_train_n"] == meta["scope_train_n"]
    else:
        json.dump(meta, open(mp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for k in OOF_FOLDS:
        fd = os.path.join(out, f"fold{k}")
        if os.path.exists(os.path.join(fd, "summary.json")):
            print(f"[OOF k={k}] zaten tamam, atlandı"); continue
        if os.path.exists(fd):
            shutil.rmtree(fd)                          # yalnızca yarım kalmış OOF turu klasörü
        free = shutil.disk_usage(ROOT).free / 2 ** 30
        if free < cfg["resources"]["min_free_disk_gb"]:
            raise SystemExit(f"Yetersiz disk: {free:.2f} GB")
        s = train_round(k, plan, store, cfg, fd)
        print(f"[OOF k={k}] tamam: heldout MAE {s['heldout_mae']:.3f}, en iyi epoch {s['best_epoch']}, {s['duration_min']} dk", flush=True)
    print("OOF TAMAMLANDI:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
