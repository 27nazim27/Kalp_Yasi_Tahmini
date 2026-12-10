"""
analyze_run.py
==============
Tamamlanmış bir eğitim çalıştırmasının (runs/<deney>/<seed_zaman>/) eğitim sonrası analizi.
YALNIZCA train ve validation verisini kullanır; test fold 10 hiçbir şekilde yüklenmez.

    python src/analyze_run.py runs/E01_primary/seed42_YYYYMMDD_HHMMSS [--console <konsol_log>]

Çıktılar reports/experiments/<deney>_seed<s>/ altına yazılır (çalıştırma klasörü değiştirilmez).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
from models import build_model  # noqa: E402
from train import BatchIterator, metrics  # noqa: E402

ROOT = D.PROJECT_ROOT
C1, C2 = "#257de0", "#f47230"            # dataviz kategorik slot 1-2 (doğrulandı)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
AGE_BINS = [18, 30, 40, 50, 60, 70, 80, 90]
AGE_LABELS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def predict(model, it, dev):
    import torch
    model.eval(); ys, ps, ids = [], [], []
    with torch.no_grad():
        for xb, yb, b in it:
            ps.append(model(torch.from_numpy(xb).to(dev)).float().cpu().numpy()); ys.append(yb); ids.append(b)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ids)


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--console")
    a = ap.parse_args(argv)
    run = os.path.abspath(a.run_dir)
    cfg = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))
    stats = json.load(open(os.path.join(run, "norm_stats.json")))
    summ = json.load(open(os.path.join(run, "summary.json")))
    ep = pd.read_csv(os.path.join(run, "epochs.csv"))
    exp, seed = cfg["experiment"]["experiment_id"], summ["seed"]
    out = os.path.join(ROOT, "reports", "experiments", f"{exp}_seed{seed}")
    os.makedirs(out, exist_ok=True)

    store = D.ECGStore(); M = store.meta
    tr, va = np.load(os.path.join(run, "train_idx.npy")), np.load(os.path.join(run, "val_idx.npy"))
    # Test koruması: çalıştırmada test satırı yok
    assert set(M.split.values[tr]) == {"train"} and set(M.split.values[va]) == {"val"}
    vp = pd.read_csv(os.path.join(run, "val_predictions.csv"))
    assert set(M.loc[vp.ecg_id, "split"]) == {"val"}

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(dev)
    model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=dev, weights_only=True))
    d, bs = cfg["data"], cfg["training"]["batch_size"]
    ytr, ptr, _ = predict(model, BatchIterator(store, tr, stats, d["window"], d["normalization"], bs, False), dev)
    yva, pva, iva = predict(model, BatchIterator(store, va, stats, d["window"], d["normalization"], bs, False), dev)
    # best.pt ile yeniden üretilen val tahmini, eğitim sırasında kaydedilenle aynı olmalı
    vp_chk = vp.set_index("ecg_id").loc[M.index.values[iva]]
    repro = float(np.abs(vp_chk.pred.values - pva).max())

    m_tr, m_va = metrics(ytr, ptr), metrics(yva, pva)
    base_mae = float(np.abs(yva - ytr.mean()).mean())       # sabit tahmin (train ortalaması) referansı
    dfv = pd.DataFrame({"ecg_id": M.index.values[iva], "age": yva, "pred": pva})
    dfv = dfv.join(M[["sex", "pacing_class", "norm_100"]], on="ecg_id")
    dfv["err"] = dfv.pred - dfv.age
    dfv["age_group"] = pd.cut(dfv.age, AGE_BINS, labels=AGE_LABELS, right=False)
    grp = dfv.groupby("age_group", observed=False).agg(n=("err", "size"), MAE=("err", lambda e: e.abs().mean()),
                                                       ortalama_hata_bias=("err", "mean"), ort_tahmin=("pred", "mean")).round(2)
    sex = dfv.groupby("sex").agg(n=("err", "size"), MAE=("err", lambda e: e.abs().mean()), bias=("err", "mean")).round(2)
    sex.index = sex.index.map({0: "erkek (0)", 1: "kadın (1)"})
    norm = dfv.groupby("norm_100").agg(n=("err", "size"), MAE=("err", lambda e: e.abs().mean()), bias=("err", "mean")).round(2)
    grp.to_csv(os.path.join(out, "val_yas_grubu_mae.csv")); dfv.to_csv(os.path.join(out, "val_tahminleri.csv"), index=False)
    slope = float(np.polyfit(yva, pva, 1)[0])

    # ---- Şekil 1: öğrenme eğrileri (aynı birim: yıl → tek eksen)
    best_ep = summ["best_epoch"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(ep.epoch, ep.train_l1, color=C1, lw=2, label="Eğitim L1 kaybı (dropout açık)")
    ax.plot(ep.epoch, ep.val_mae, color=C2, lw=2, label="Doğrulama MAE")
    ax.axvline(best_ep, color=INK2, lw=1, ls="--")
    ax.text(best_ep, ax.get_ylim()[0], f" en iyi epoch {best_ep}", color=INK2, fontsize=8, va="bottom")
    for s, c, txt in [(ep.train_l1, C1, "eğitim"), (ep.val_mae, C2, "doğrulama")]:
        ax.annotate(f"{txt} {s.iloc[-1]:.2f}", (ep.epoch.iloc[-1], s.iloc[-1]), xytext=(4, 0),
                    textcoords="offset points", color=INK, fontsize=8, va="center")
    ax.set_xlabel("Epoch", color=INK); ax.set_ylabel("Yıl (L1 / MAE)", color=INK)
    ax.set_title(f"{exp} · seed {seed} · öğrenme eğrileri", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(out, "ogrenme_egrileri.png"), dpi=150); plt.close(fig)

    # ---- Şekil 2: tahmin vs gerçek (yalnızca validation)
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.scatter(yva, pva, s=9, color=C1, alpha=0.35, edgecolors="none")
    lim = (15, 95); ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    ax.text(88, 91, "y = x", color=INK2, fontsize=8, ha="right")
    xs = np.array(lim); b1, b0 = np.polyfit(yva, pva, 1)
    ax.plot(xs, b0 + b1 * xs, color=C2, lw=2)
    ax.text(92, b0 + b1 * 92, f"doğrusal uyum\neğim {b1:.2f}", color=INK, fontsize=8, ha="right", va="top")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("Kronolojik yaş (yıl)", color=INK); ax.set_ylabel("Tahmin edilen yaş (yıl)", color=INK)
    ax.set_title(f"Doğrulama (fold 9, n={len(yva)}): MAE {m_va['mae']:.2f}, r {m_va['pearson_r']:.3f}", color=INK, fontsize=10, loc="left")
    style(ax); fig.tight_layout(); fig.savefig(os.path.join(out, "val_tahmin_gercek.png"), dpi=150); plt.close(fig)

    # ---- Şekil 3: yaş grubuna göre val MAE
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(grp.index.astype(str), grp.MAE, color=C1, width=0.7)
    for b_, v, n in zip(bars, grp.MAE, grp.n):
        ax.text(b_.get_x() + b_.get_width() / 2, v / 2, f"{v:.1f}\n(n={n})", ha="center", va="center", fontsize=7.5, color="#ffffff")
    ax.axhline(m_va["mae"], color=INK2, lw=1, ls="--", zorder=0)
    ax.set_ylabel("MAE (yıl)", color=INK); ax.set_xlabel("Yaş grubu", color=INK)
    ax.set_title(f"Doğrulama MAE · yaş grubuna göre (kesikli çizgi: genel MAE {m_va['mae']:.2f})", color=INK, fontsize=10, loc="left"); ax.set_ylim(0, grp.MAE.max() * 1.3)
    style(ax); ax.grid(False, axis="x"); fig.tight_layout(); fig.savefig(os.path.join(out, "val_yas_grubu_mae.png"), dpi=150); plt.close(fig)

    # ---- Konsol uyarıları
    warns = []
    if a.console and os.path.exists(a.console):
        txt = open(a.console, encoding="utf-8", errors="replace").read()
        shutil.copy(a.console, os.path.join(out, "konsol.log"))
        warns = [l for l in txt.splitlines() if any(k in l.lower() for k in ("warn", "error", "traceback", "nan", "uyarı"))]

    ck = {f: round(os.path.getsize(os.path.join(run, f)) / 2 ** 20, 1) for f in sorted(os.listdir(run))}
    total_s = float(ep.sec.sum())
    early = summ["epochs_run"] < cfg["training"]["max_epochs"]
    T = lambda df: df.to_markdown()
    rep = f"""# {exp} · seed {seed} — ilk eğitim sonucu (yalnız train/validation)

- Çalıştırma klasörü: `{os.path.relpath(run, ROOT)}`
- **Test fold 10 yüklenmedi / değerlendirilmedi** (train ve val indisleri doğrulandı: yalnız `train` / `val`).
- Kapsam: train {len(tr)} kayıt ({len(set(M.patient_id.values[tr]))} hasta), val {len(va)} kayıt ({len(set(M.patient_id.values[va]))} hasta);
  kesin pacing train/val'de {int((M.pacing_class.values[np.r_[tr, va]] == "definite").sum())}; 12591 train'de: {int(M.loc[12591, 'idx']) in set(tr)}.
- Pencere {d['window']} · normalizasyon {d['normalization']} · batch {bs} · tohum {seed}

## Eğitim
| | |
|---|---|
| Toplam süre | {total_s/60:.1f} dk ({len(ep)} epoch, ortalama {ep.sec.mean():.1f} s/epoch) |
| Tepe GPU belleği (epoch başına max) | {int(ep.peak_vram_mb.max())} MB / 6144 MB |
| Çalıştırılan epoch | {summ['epochs_run']} / {cfg['training']['max_epochs']} |
| Erken durdurma | {"evet (sabır " + str(cfg['training']['early_stopping_patience']) + ")" if early else "hayır (en fazla epoch)"} |
| En iyi epoch | {best_ep} (val MAE {summ['best_val_mae']:.3f}) |
| Son öğrenme oranı | {ep.lr.iloc[-1]:.2e} |

## Metrikler (en iyi checkpoint, `best.pt`)
| Küme | n | MAE | RMSE | Pearson r | Bias (tahmin−gerçek) |
|---|---|---|---|---|---|
| Train (eval modu) | {len(ytr)} | {m_tr['mae']:.3f} | {m_tr['rmse']:.3f} | {m_tr['pearson_r']:.3f} | {m_tr['bias']:+.3f} |
| Validation | {len(yva)} | {m_va['mae']:.3f} | {m_va['rmse']:.3f} | {m_va['pearson_r']:.3f} | {m_va['bias']:+.3f} |
| Referans: sabit tahmin (train ortalaması) | {len(yva)} | {base_mae:.3f} | | | |

- Tahmin–gerçek regresyon eğimi (val): {slope:.3f} (1'den küçük → ortalamaya regresyon)
- `best.pt` ile yeniden hesaplanan val tahminleri, eğitimde kaydedilenle max |fark| = {repro:.2e} yıl

## Yaş gruplarına göre validation MAE
{T(grp)}

### Cinsiyete göre (val)
{T(sex)}

### NORM=100 alt grubu (val)
{T(norm)}

## Epoch günlüğü
{T(ep.round(4).set_index('epoch'))}

## Checkpoint ve çıktı dosyaları (MB)
{T(pd.Series(ck, name='MB').to_frame())}

Checkpoint toplamı: {ck.get('best.pt', 0) + ck.get('last.pt', 0):.1f} MB (sınır {cfg['resources']['max_checkpoint_mb_per_run']} MB).

## Şekiller
- `ogrenme_egrileri.png`, `val_tahmin_gercek.png`, `val_yas_grubu_mae.png`

## Uyarılar / hatalar (konsol)
{chr(10).join('- `' + w.strip()[:200] + '`' for w in warns) if warns else 'Konsolda uyarı/hata satırı bulunmadı.'}
"""
    open(os.path.join(out, "sonuc_raporu.md"), "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
