"""
train.py
========
EKG → yaş regresyonu eğitim betiği (tasarım + kuru çalıştırma).

Kullanım
--------
    python src/train.py --experiment E01_primary --dry-run               # eğitim YOK: kapsam/veri/bellek kontrolü
    python src/train.py --experiment E01_primary --seed 42 --confirm-training   # (kullanıcı onayından sonra)

Güvenceler
----------
* `--confirm-training` verilmeden optimizer adımı atılmaz.
* Test fold'u (10) bu betikte hiç yüklenmez; yalnızca train ve val indisleri oluşturulur.
* Normalizasyon istatistikleri deneyin kendi eğitim kapsamından öğrenilir ve çalıştırma klasörüne yazılır.
* Model seçimi ve erken durdurma yalnızca val MAE ile yapılır.
* Checkpoint: best.pt (yalnız ağırlık) + last.pt (ağırlık+optimizer) — her çalıştırmada en fazla 2 dosya,
  boyut sınırı denetlenir. Mevcut çalıştırma klasörünün üzerine yazılmaz.
* VRAM: süreç başına bellek tavanı (vram_fraction_cap) uygulanır; tepe bellek kaydedilir.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as _dt
import json
import os
import random
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
import age_balance as AB  # noqa: E402  (yalnız E09/E10 etkinken kullanılır)

ROOT = D.PROJECT_ROOT
CFG_DIR = os.path.join(ROOT, "configs")


# ----------------------------------------------------------------------------- konfigürasyon
ATOMIC_KEYS = {"excluded_ecg_ids"}      # birleştirilmez, deney dosyasındaki değerle tamamen değiştirilir


def _deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if k not in ATOMIC_KEYS and isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(experiment: str) -> dict:
    base = json.load(open(os.path.join(CFG_DIR, "base.json"), encoding="utf-8"))
    exp = json.load(open(os.path.join(CFG_DIR, "experiments", f"{experiment}.json"), encoding="utf-8"))
    cfg = _deep_update(base, exp["overrides"])
    cfg["experiment"] = {k: exp[k] for k in ("experiment_id", "description", "phase", "seeds")}
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    d, t, r = cfg["data"], cfg["training"], cfg["resources"]
    assert d["window"] in D.WINDOWS, d["window"]
    assert d["normalization"] in ("per_lead_dataset", "none", "global"), d["normalization"]
    assert d["pacing_policy"] in D.PACING_POLICIES, d["pacing_policy"]
    assert set(d["train_folds"]) == set(range(1, 9)) and d["val_folds"] == [9] and d["test_folds"] == [10]
    assert not set(d["train_folds"]) & set(d["test_folds"]) and not set(d["val_folds"]) & set(d["test_folds"])
    assert t["batch_size"] > 0 and r["vram_limit_gb"] <= 6.0
    assert cfg["evaluation"]["test_evaluation_unlocked"] is False, "Test değerlendirmesi kilitli olmalı"
    aw, smp = cfg["optim"].get("age_weighting"), t.get("sampler")
    assert not (aw and smp), "Yaş-ağırlıklı loss ve dengeli örnekleme aynı deneyde birlikte kullanılamaz"
    for blk in (aw, smp):
        if blk:
            assert blk["bins"] == AB.BINS and 0 < blk["alpha"] <= 1 and blk["fit_on"] == "train_idx", blk
    if aw:
        assert aw["normalize"] == "train_record_mean_1" and aw["batch_renormalize"] is False, aw
    if smp:
        assert smp["type"] == "age_group_balanced" and smp["within_group"] == "uniform_record", smp
        assert smp["replacement"] is True and smp["epoch_size"] == "n_train", smp


def balance_mode(cfg: dict) -> str:
    """'none' (E01 ve önceki tüm deneyler) | 'weighted_loss' (E09) | 'balanced_sampler' (E10)."""
    if cfg["optim"].get("age_weighting"):
        return "weighted_loss"
    if cfg["training"].get("sampler"):
        return "balanced_sampler"
    return "none"


# ----------------------------------------------------------------------------- veri
def build_splits(cfg: dict, store: D.ECGStore) -> dict:
    sc = D.scope_v2(store.meta, cfg["data"]["pacing_policy"], cfg["data"]["subset"],
                    exclude_ids=[int(k) for k in cfg["data"].get("excluded_ecg_ids", {})])
    tr = store.meta.idx.values[sc.use_train.values]
    va = store.meta.idx.values[sc.use_val.values]
    pt, pv = set(store.meta.patient_id.values[tr]), set(store.meta.patient_id.values[va])
    assert not pt & pv, "train/val hasta çakışması"
    assert set(store.meta.strat_fold.values[tr]) <= set(cfg["data"]["train_folds"])
    assert set(store.meta.strat_fold.values[va]) <= set(cfg["data"]["val_folds"])
    return {"scope": sc, "train_idx": tr, "val_idx": va}           # test indisi bilinçli olarak YOK


class BatchIterator:
    """Memmap'ten toplu okuma; deterministik karıştırma; normalizasyon anında."""

    def __init__(self, store, idx, stats, window, scheme, batch_size, shuffle, seed=0):
        self.store, self.idx, self.stats = store, np.asarray(idx), stats
        self.window, self.scheme, self.bs, self.shuffle = window, scheme, batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.y = store.meta.age.values.astype(np.float32)

    def __len__(self):
        return int(np.ceil(len(self.idx) / self.bs))

    def __iter__(self):
        order = self.rng.permutation(len(self.idx)) if self.shuffle else np.arange(len(self.idx))
        for k in range(0, len(order), self.bs):
            b = self.idx[order[k:k + self.bs]]
            x = D.normalize(self.store.get(b, self.window), self.scheme, self.stats)
            yield np.ascontiguousarray(x.transpose(0, 2, 1)), self.y[b], b


# ----------------------------------------------------------------------------- yardımcılar
def set_seed(seed: int, deterministic: bool):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def metrics(y, p) -> dict:
    e = p - y
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "pearson_r": float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 else float("nan"), "bias": float(e.mean())}


def disk_free_gb(path: str) -> float:
    return shutil.disk_usage(path).free / 2 ** 30


# ----------------------------------------------------------------------------- kuru çalıştırma
def dry_run(cfg: dict, seed: int) -> dict:
    """Eğitim YAPMAZ: kapsam, normalizasyon, veri hattı ve GPU belleğini doğrular. Hiçbir checkpoint yazmaz."""
    import torch
    from models import build_model, count_params
    store = D.ECGStore()
    sp = build_splits(cfg, store)
    d = cfg["data"]
    stats = D.fit_norm_stats_v2(store, sp["train_idx"], sp["scope"], window=d["window"])
    it = BatchIterator(store, sp["train_idx"], stats, d["window"], d["normalization"], cfg["training"]["batch_size"], True, seed)
    t0 = time.time(); xb, yb, _ = next(iter(it)); t_batch = time.time() - t0
    rep = {"experiment": cfg["experiment"]["experiment_id"], "seed": seed,
           "n_train": int(len(sp["train_idx"])), "n_val": int(len(sp["val_idx"])),
           "patients_train": int(len(set(store.meta.patient_id.values[sp["train_idx"]]))),
           "patients_val": int(len(set(store.meta.patient_id.values[sp["val_idx"]]))),
           "test_indices_built": False,
           "batch_shape": list(xb.shape), "batch_finite": bool(np.isfinite(xb).all()),
           "batch_read_s": round(t_batch, 3), "steps_per_epoch": len(it),
           "norm_stats_n_train": stats["n_train_records"], "norm_per_lead_std": [round(v, 5) for v in stats["per_lead_std"]],
           "train_age_mean": float(store.meta.age.values[sp["train_idx"]].mean())}
    model = build_model(cfg, out_bias_init=rep["train_age_mean"])
    rep["params"] = count_params(model)
    rep["ckpt_mb_best_weights"] = round(rep["params"] * 4 / 2 ** 20, 1)
    rep["ckpt_mb_last_full"] = round(rep["params"] * 4 * 3 / 2 ** 20, 1)
    rep["ckpt_within_limit"] = rep["ckpt_mb_best_weights"] + rep["ckpt_mb_last_full"] <= cfg["resources"]["max_checkpoint_mb_per_run"]
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.cuda.set_per_process_memory_fraction(cfg["resources"]["vram_fraction_cap"])
        model = model.to(dev)
        with torch.no_grad():                                      # gerçek batch: yalnızca ileri geçiş şekil kontrolü
            out = model(torch.from_numpy(xb).to(dev))
        rep["forward_out_shape"] = list(out.shape)
        torch.cuda.reset_peak_memory_stats()
        xs = torch.randn(*xb.shape, device=dev); ys = torch.randn(xb.shape[0], device=dev)   # sentetik: bellek ölçümü
        loss = (model(xs) - ys).abs().mean(); loss.backward()          # optimizer YOK → ağırlık güncellenmez
        rep["peak_vram_mb_fwd_bwd"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        rep["vram_ok"] = rep["peak_vram_mb_fwd_bwd"] / 1024 < cfg["resources"]["vram_limit_gb"] * cfg["resources"]["vram_fraction_cap"]
        rep["gpu"] = torch.cuda.get_device_name(0)
    rep["disk_free_gb"] = round(disk_free_gb(ROOT), 2)
    rep["disk_ok"] = rep["disk_free_gb"] >= cfg["resources"]["min_free_disk_gb"]
    mode = balance_mode(cfg)
    rep["balance_mode"] = mode
    if mode != "none":
        blk = cfg["optim"]["age_weighting"] if mode == "weighted_loss" else cfg["training"]["sampler"]
        bal = AB.fit_balance(store.meta, sp["train_idx"], blk["alpha"], blk["bins"])
        rep["balance"] = {k: bal[k] for k in ("n_g", "q_g", "w_g", "kish_ess", "w_max_over_min", "train_idx_sha1")}
        if mode == "balanced_sampler":
            sit = AB.AgeBalancedBatchIterator(store, sp["train_idx"], stats, d["window"], d["normalization"],
                                              cfg["training"]["batch_size"], bal, seed)
            draws = np.concatenate([b for _, _, b in sit])
            rep["sampler_first_epoch"] = sit.epoch_log[0]
            rep["sampler_draws_subset_of_train"] = bool(np.isin(draws, sp["train_idx"]).all())
            rep["sampler_draws_split"] = sorted(set(store.meta.split.values[draws]))
    rep["optimizer_steps"] = 0
    return rep


# ----------------------------------------------------------------------------- eğitim
def train(cfg: dict, seed: int) -> str:
    import torch
    from models import build_model
    d, t, o, r = cfg["data"], cfg["training"], cfg["optim"], cfg["resources"]
    if disk_free_gb(ROOT) < r["min_free_disk_gb"]:
        raise RuntimeError("Yetersiz disk alanı")
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(ROOT, r["runs_root"], cfg["experiment"]["experiment_id"], f"seed{seed}_{stamp}")
    os.makedirs(run_dir, exist_ok=False)                           # üzerine yazma yok

    set_seed(seed, t["deterministic"])
    dev = torch.device(r["device"] if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(r["vram_fraction_cap"])

    store = D.ECGStore()
    sp = build_splits(cfg, store)
    stats = D.fit_norm_stats_v2(store, sp["train_idx"], sp["scope"], window=d["window"])
    json.dump(stats, open(os.path.join(run_dir, "norm_stats.json"), "w"), indent=1)
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    np.save(os.path.join(run_dir, "train_idx.npy"), sp["train_idx"]); np.save(os.path.join(run_dir, "val_idx.npy"), sp["val_idx"])

    y_mean = float(store.meta.age.values[sp["train_idx"]].mean())
    model = build_model(cfg, out_bias_init=y_mean).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=o["scheduler_factor"],
                                                       patience=o["scheduler_patience"], min_lr=o["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=t["amp"] and dev.type == "cuda")
    mode, w_rec, bal_log = balance_mode(cfg), None, None
    if mode == "none":                                             # E01 ve önceki deneyler: değişmeyen yol
        tr_it = BatchIterator(store, sp["train_idx"], stats, d["window"], d["normalization"], t["batch_size"], True, seed)
    else:
        blk = o["age_weighting"] if mode == "weighted_loss" else t["sampler"]
        bal = AB.fit_balance(store.meta, sp["train_idx"], blk["alpha"], blk["bins"])     # yalnız train_idx
        json.dump(bal, open(os.path.join(run_dir, "age_balance.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        if mode == "weighted_loss":
            w_rec = AB.record_weights(store.meta, sp["train_idx"], bal)
            tr_it = BatchIterator(store, sp["train_idx"], stats, d["window"], d["normalization"], t["batch_size"], True, seed)
        else:
            tr_it = AB.AgeBalancedBatchIterator(store, sp["train_idx"], stats, d["window"], d["normalization"],
                                                t["batch_size"], bal, seed)
        tr_set, val_pat = set(sp["train_idx"].tolist()), set(store.meta.patient_id.values[sp["val_idx"]])
        bal_f = open(os.path.join(run_dir, "balance_log.csv"), "w", newline="")
        bal_log = csv.writer(bal_f); bal_hdr = None
        t_run0 = time.time()
    va_it = BatchIterator(store, sp["val_idx"], stats, d["window"], d["normalization"], t["batch_size"], False)

    log_f = open(os.path.join(run_dir, "epochs.csv"), "w", newline="")
    log = csv.writer(log_f); log.writerow(["epoch", "train_l1", "val_mae", "val_rmse", "val_r", "val_bias", "lr", "sec", "peak_vram_mb"])
    best, bad, best_epoch = float("inf"), 0, -1
    for ep in range(1, t["max_epochs"] + 1):
        t0 = time.time(); model.train(); tot, n = 0.0, 0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tot_u, ep_pat = 0.0, set()
        for xb, yb, bidx in tr_it:
            x, y = torch.from_numpy(xb).to(dev, non_blocking=True), torch.from_numpy(yb).to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=t["amp"] and dev.type == "cuda"):
                out = model(x)
                if w_rec is None:                                  # E01 / E10: değişmeyen ağırlıksız L1
                    loss = torch.nn.functional.l1_loss(out, y)
                else:                                              # E09: (1/|B|) Σ w_i |ŷ_i − y_i|
                    loss = AB.weighted_l1(out, y, torch.from_numpy(w_rec[bidx]).to(dev))
            if mode != "none":                                     # yalnız E09/E10: güvenlik + ağırlıksız L1 kaydı
                if not set(bidx.tolist()) <= tr_set or set(store.meta.split.values[bidx]) != {"train"}:
                    raise RuntimeError("Eğitim batch'inde train dışı kayıt")
                ep_pat.update(store.meta.patient_id.values[bidx].tolist())
                tot_u += float((out.detach().float() - y).abs().sum().item())
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip_norm"])
            scaler.step(opt); scaler.update()
            tot += loss.detach().item() * len(yb); n += len(yb)       # yalnızca loglama
        model.eval(); ys, ps, ids = [], [], []
        with torch.no_grad():
            for xb, yb, b in va_it:
                ps.append(model(torch.from_numpy(xb).to(dev)).float().cpu().numpy()); ys.append(yb); ids.append(b)
        ys, ps, ids = np.concatenate(ys), np.concatenate(ps), np.concatenate(ids)
        m = metrics(ys, ps); sched.step(m["mae"])
        peak = round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev.type == "cuda" else 0
        log.writerow([ep, tot / n, m["mae"], m["rmse"], m["pearson_r"], m["bias"], opt.param_groups[0]["lr"], round(time.time() - t0, 1), peak]); log_f.flush()
        if bal_log is not None:
            if ep_pat & val_pat:
                raise RuntimeError("Eğitimde val hastası görüldü")
            row = {"epoch": ep, "train_loss_optimized": tot / n, "train_l1_unweighted": tot_u / n,
                   "patients_seen": len(ep_pat), "val_patient_overlap": 0}
            if mode == "balanced_sampler":
                row.update(tr_it.epoch_log[-1])
            if bal_hdr is None:
                bal_hdr = list(row); bal_log.writerow(bal_hdr)
            bal_log.writerow([row[k] for k in bal_hdr]); bal_f.flush()
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep},
                   os.path.join(run_dir, "last.pt"))
        if m["mae"] < best:
            best, bad, best_epoch = m["mae"], 0, ep
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
            ecg = store.meta.index.values[ids]
            np.savetxt(os.path.join(run_dir, "val_predictions.csv"), np.c_[ecg, ys, ps], delimiter=",",
                       header="ecg_id,age,pred", comments="", fmt=["%d", "%.1f", "%.4f"])
        else:
            bad += 1
        size_mb = sum(os.path.getsize(os.path.join(run_dir, f)) for f in ("best.pt", "last.pt")) / 2 ** 20
        if size_mb > r["max_checkpoint_mb_per_run"]:
            raise RuntimeError(f"Checkpoint sınırı aşıldı: {size_mb:.1f} MB")
        print(f"[{ep:03d}] train L1 {tot/n:.3f} | val MAE {m['mae']:.3f} r {m['pearson_r']:.3f} | {peak} MB", flush=True)
        if bad >= t["early_stopping_patience"]:
            break
    log_f.close()
    json.dump({"best_val_mae": best, "best_epoch": best_epoch, "epochs_run": ep, "seed": seed},
              open(os.path.join(run_dir, "summary.json"), "w"), indent=1)
    if bal_log is not None:
        bal_f.close()
        json.dump({"balance_mode": mode, "seed": seed, "duration_min": round((time.time() - t_run0) / 60, 2),
                   "finished_at": _dt.datetime.now().isoformat(timespec="seconds"), "best_epoch": best_epoch,
                   "epochs_run": ep, "test_indices_built": False},
                  open(os.path.join(run_dir, "run_meta.json"), "w"), indent=1)
    return run_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm-training", action="store_true")
    ap.add_argument("--max-epochs", type=int, help="yalnız regresyon/tekrarlanabilirlik kontrolü (kısa koşu)")
    ap.add_argument("--runs-root", help="yalnız regresyon kontrolü: çıktı kökü (varsayılan config'teki runs)")
    a = ap.parse_args(argv)
    cfg = load_config(a.experiment)
    if a.max_epochs is not None:
        cfg["training"]["max_epochs"] = a.max_epochs
    if a.runs_root is not None:
        cfg["resources"]["runs_root"] = a.runs_root
    seed = a.seed if a.seed is not None else cfg["experiment"]["seeds"][0]
    if cfg["experiment"]["phase"].endswith("disabled") and not a.dry_run:
        raise SystemExit(f"{a.experiment} bu aşamada devre dışı ({cfg['experiment']['phase']})")
    if a.dry_run:
        print(json.dumps(dry_run(cfg, seed), indent=1, ensure_ascii=False))
        return 0
    if not a.confirm_training:
        raise SystemExit("Eğitim için açık onay gerekir: --confirm-training (kullanıcı onayından sonra).")
    print("Çalıştırma klasörü:", train(cfg, seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
