"""
compare_runs.py
===============
Faz-3 aşama-2 deneylerinin karşılaştırmalı analizi + E01 kalibrasyon analizi.
YALNIZCA train ve validation (fold 9) kullanılır; test fold 10 yüklenmez.
Çalıştırma klasörleri ve mevcut raporlar salt-okunur; çıktılar reports/experiments/comparison/ altına yazılır.

    python src/compare_runs.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
from models import build_model  # noqa: E402
from train import BatchIterator, metrics  # noqa: E402

ROOT = D.PROJECT_ROOT
OUT = os.path.join(ROOT, "reports", "experiments", "comparison")
RUNS = [("E01_primary", 42), ("E01_primary", 123), ("E01_primary", 2026),
        ("E02_norm_none", 42), ("E03_norm_global", 42), ("E04_window_full", 42)]
LABEL = {"E01_primary": "E01 per_lead_dataset · 1–9 s", "E02_norm_none": "E02 none · 1–9 s",
         "E03_norm_global": "E03 global · 1–9 s", "E04_window_full": "E04 per_lead_dataset · 0–10 s"}
SHORT = {"E02_norm_none": "E02 none", "E03_norm_global": "E03 global", "E04_window_full": "E04 0–10 s"}
COL = {"E01_primary": "#257de0", "E02_norm_none": "#f47230", "E03_norm_global": "#00b894", "E04_window_full": "#f2a600"}
MARK = {"E01_primary": "o", "E02_norm_none": "s", "E03_norm_global": "^", "E04_window_full": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BINS = [18, 30, 40, 50, 60, 70, 80, 90]
GROUPS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
N_BOOT = 2000
RNG = np.random.default_rng(20261130)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def find_run(exp, seed):
    c = sorted(glob.glob(os.path.join(ROOT, "runs", exp, f"seed{seed}_*")))
    if len(c) != 1:
        raise RuntimeError(f"{exp} seed {seed}: {len(c)} çalıştırma klasörü bulundu")
    return c[0]


def predict(model, it, dev):
    import torch
    model.eval(); ys, ps, ids = [], [], []
    with torch.no_grad():
        for xb, yb, b in it:
            ps.append(model(torch.from_numpy(xb).to(dev)).float().cpu().numpy()); ys.append(yb); ids.append(b)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ids)


def group_table(age, err):
    g = pd.cut(age, BINS, labels=GROUPS, right=False)
    df = pd.DataFrame({"g": g, "e": err})
    return df.groupby("g", observed=False).e.agg(MAE=lambda e: np.abs(e).mean(), bias="mean", n="size")


def patient_bootstrap_delta(ae_a, ae_b, pid):
    """Hasta düzeyinde küme bootstrap: Δ = MAE(a) − MAE(b), aynı val kayıtları üzerinde eşleştirilmiş."""
    up = np.unique(pid); pos = {p: np.where(pid == p)[0] for p in up}
    d = ae_a - ae_b; out = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = np.concatenate([pos[p] for p in RNG.choice(up, len(up), replace=True)])
        out[k] = d[idx].mean()
    return float(d.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    os.makedirs(OUT, exist_ok=True)
    store = D.ECGStore(); M = store.meta
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows, preds, groups, curves = [], {}, {}, {}
    val_ref = None
    for exp, seed in RUNS:
        run = find_run(exp, seed)
        cfg = json.load(open(os.path.join(run, "config.json"), encoding="utf-8"))
        stats = json.load(open(os.path.join(run, "norm_stats.json")))
        summ = json.load(open(os.path.join(run, "summary.json")))
        ep = pd.read_csv(os.path.join(run, "epochs.csv"))
        tr, va = np.load(os.path.join(run, "train_idx.npy")), np.load(os.path.join(run, "val_idx.npy"))
        assert set(M.split.values[tr]) == {"train"} and set(M.split.values[va]) == {"val"}   # test yok
        if val_ref is None:
            val_ref = np.sort(va)
        assert np.array_equal(np.sort(va), val_ref), "Deneyler aynı val kümesini kullanmalı"
        model = build_model(cfg).to(dev)
        model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=dev, weights_only=True))
        d, bs = cfg["data"], cfg["training"]["batch_size"]
        ytr, ptr, _ = predict(model, BatchIterator(store, tr, stats, d["window"], d["normalization"], bs, False), dev)
        yva, pva, iva = predict(model, BatchIterator(store, np.sort(va), stats, d["window"], d["normalization"], bs, False), dev)
        mt, mv = metrics(ytr, ptr), metrics(yva, pva)
        slope, icpt = np.polyfit(yva, pva, 1)
        rows.append({"deney": exp, "seed": seed, "çalıştırma": os.path.relpath(run, ROOT).replace("\\", "/"),
                     "pencere": d["window"], "normalizasyon": d["normalization"], "n_train": len(tr), "n_val": len(va),
                     "val_MAE": mv["mae"], "val_RMSE": mv["rmse"], "val_r": mv["pearson_r"], "val_eğim": slope,
                     "val_kesişim": icpt, "val_bias": mv["bias"], "train_MAE_eval": mt["mae"],
                     "fark_val−train": mv["mae"] - mt["mae"], "en_iyi_epoch": summ["best_epoch"],
                     "epoch": summ["epochs_run"], "süre_dk": ep.sec.sum() / 60, "s/epoch": ep.sec.mean(),
                     "tepe_VRAM_MB": int(ep.peak_vram_mb.max()),
                     "ckpt_MB": sum(os.path.getsize(os.path.join(run, f)) for f in ("best.pt", "last.pt")) / 2 ** 20})
        preds[(exp, seed)] = pd.DataFrame({"idx": iva, "age": yva, "pred": pva})
        groups[(exp, seed)] = group_table(yva, pva - yva)
        curves[(exp, seed)] = ep

    res = pd.DataFrame(rows)
    res.round(4).to_csv(os.path.join(OUT, "calistirma_metrikleri.csv"), index=False)
    pid = M.patient_id.values[val_ref]
    age = M.age.values[val_ref].astype(float)

    # --- E01 seed özeti (ortalama ± std, ddof=1)
    num = ["val_MAE", "val_RMSE", "val_r", "val_eğim", "val_bias", "train_MAE_eval", "fark_val−train", "en_iyi_epoch", "süre_dk"]
    e01 = res[res.deney == "E01_primary"][num]
    e01_sum = pd.DataFrame({"ortalama": e01.mean(), "std": e01.std(ddof=1), "min": e01.min(), "max": e01.max()})
    e01_sum.round(4).to_csv(os.path.join(OUT, "E01_seed_ozeti.csv"))

    # --- Deney karşılaştırması: E02–E04 (seed 42) vs E01 seed 42, eşleştirilmiş hasta-bootstrap
    ae = {k: np.abs(v.pred.values - v.age.values) for k, v in preds.items()}
    for k, v in preds.items():
        assert np.array_equal(v.idx.values, val_ref)
    cmp_rows = []
    for exp in ["E02_norm_none", "E03_norm_global", "E04_window_full"]:
        dlt, lo, hi = patient_bootstrap_delta(ae[(exp, 42)], ae[("E01_primary", 42)], pid)
        cmp_rows.append({"karşılaştırma": f"{exp} − E01 (seed 42)", "ΔMAE": dlt, "%95 GA alt": lo, "%95 GA üst": hi})
    # Seed değişkenliği referansı: E01 seed çiftleri
    for a, b in [(123, 42), (2026, 42), (2026, 123)]:
        dlt, lo, hi = patient_bootstrap_delta(ae[("E01_primary", a)], ae[("E01_primary", b)], pid)
        cmp_rows.append({"karşılaştırma": f"E01 seed {a} − seed {b} (yalnız tohum farkı)", "ΔMAE": dlt, "%95 GA alt": lo, "%95 GA üst": hi})
    cmp = pd.DataFrame(cmp_rows).set_index("karşılaştırma")
    cmp.round(3).to_csv(os.path.join(OUT, "eslestirilmis_karsilastirma.csv"))

    # --- Yaş grubu tabloları
    g_mae = pd.DataFrame({f"{e} s{s}": groups[(e, s)].MAE for e, s in RUNS})
    g_bias = pd.DataFrame({f"{e} s{s}": groups[(e, s)].bias for e, s in RUNS})
    e01_cols = [c for c in g_mae.columns if c.startswith("E01")]
    g_mae.insert(0, "E01 ort", g_mae[e01_cols].mean(1)); g_mae.insert(1, "E01 std", g_mae[e01_cols].std(1, ddof=1))
    g_bias.insert(0, "E01 ort", g_bias[e01_cols].mean(1)); g_bias.insert(1, "E01 std", g_bias[e01_cols].std(1, ddof=1))
    g_mae["n"] = groups[("E01_primary", 42)].n; g_bias["n"] = groups[("E01_primary", 42)].n
    g_mae.round(3).to_csv(os.path.join(OUT, "yas_grubu_mae.csv")); g_bias.round(3).to_csv(os.path.join(OUT, "yas_grubu_bias.csv"))

    # --- Kalibrasyon analizi (E01; yalnızca val; iyimser in-sample vs hasta-gruplu çapraz uyum)
    cal_rows, cal_groups = [], {}
    for s in (42, 123, 2026):
        p = preds[("E01_primary", s)].pred.values; y = age
        raw = metrics(y, p)
        b_ins, a_ins = np.polyfit(p, y, 1)                     # y ≈ a + b·p (ters regresyon)
        p_ins = a_ins + b_ins * p
        d1, c1 = np.polyfit(y, p, 1)                            # p ≈ c + d·y  → p' = (p − c)/d (klasik yaş-tahmini düzeltmesi)
        p_inv = (p - c1) / d1
        # Hasta gruplu 5 katlı çapraz uyum (val içinde): katsayılar 4/5'te öğrenilir, 1/5'te uygulanır
        up = np.unique(pid); perm = RNG.permutation(up); fold_of = {q: k % 5 for k, q in enumerate(perm)}
        f = np.array([fold_of[q] for q in pid])
        p_cf_lin, p_cf_inv = np.empty_like(p), np.empty_like(p)
        for k in range(5):
            trm, tem = f != k, f == k
            b_, a_ = np.polyfit(p[trm], y[trm], 1); p_cf_lin[tem] = a_ + b_ * p[tem]
            d_, c_ = np.polyfit(y[trm], p[trm], 1); p_cf_inv[tem] = (p[tem] - c_) / d_
        for name, q, kind in [("ham (kalibrasyonsuz)", p, "—"),
                              ("doğrusal y~p, aynı val'de öğren/uygula", p_ins, "İYİMSER (in-sample)"),
                              ("ters p~y düzeltmesi, aynı val'de öğren/uygula", p_inv, "İYİMSER (in-sample)"),
                              ("doğrusal y~p, hasta-gruplu 5 kat çapraz uyum", p_cf_lin, "çapraz uyum (val içi)"),
                              ("ters p~y, hasta-gruplu 5 kat çapraz uyum", p_cf_inv, "çapraz uyum (val içi)")]:
            m = metrics(y, q); sl = np.polyfit(y, q, 1)[0]
            cal_rows.append({"seed": s, "yöntem": name, "tür": kind, "MAE": m["mae"], "RMSE": m["rmse"], "r": m["pearson_r"],
                             "bias": m["bias"], "eğim(tahmin~yaş)": sl})
            if s == 42:
                cal_groups[name] = group_table(y, q - y)
        if s == 42:
            coef42 = {"y~p: a": a_ins, "y~p: b": b_ins, "p~y: c": c1, "p~y: d": d1}
    cal = pd.DataFrame(cal_rows)
    cal.round(4).to_csv(os.path.join(OUT, "kalibrasyon_E01.csv"), index=False)
    cal_sum = cal.groupby(["yöntem", "tür"], sort=False)[["MAE", "RMSE", "bias", "eğim(tahmin~yaş)"]].agg(["mean", "std"]).round(3)
    cal_g = pd.DataFrame({k: v.MAE for k, v in cal_groups.items()}).round(2)
    cal_gb = pd.DataFrame({k: v.bias for k, v in cal_groups.items()}).round(2)

    # ------------------------------------------------------------------ şekiller
    # 1) Val MAE: deney başına nokta grafiği (E01'de 3 seed + ortalama)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    order = ["E01_primary", "E02_norm_none", "E03_norm_global", "E04_window_full"]
    for yi, exp in enumerate(order):
        v = res[res.deney == exp].val_MAE.values
        ax.scatter(v, np.full(len(v), yi), s=46, color=COL[exp], marker=MARK[exp], zorder=3,
                   edgecolors="white", linewidths=1.5)
        if len(v) > 1:
            ax.plot([v.min(), v.max()], [yi, yi], color=COL[exp], lw=2, zorder=2)
            ax.text(v.max() + 0.03, yi, f"ort {v.mean():.2f} ± {v.std(ddof=1):.2f} (3 seed)", va="center", fontsize=8, color=INK)
        else:
            ax.text(v[0] + 0.03, yi, f"{v[0]:.2f} (seed 42)", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([LABEL[e] for e in order], fontsize=8, color=INK)
    ax.invert_yaxis(); ax.set_xlabel("Doğrulama MAE (yıl) — düşük daha iyi", color=INK)
    lo_, hi_ = res.val_MAE.min(), res.val_MAE.max(); ax.set_xlim(lo_ - 0.15, hi_ + 0.75)
    ax.set_title("Doğrulama MAE (fold 9) · deney karşılaştırması", color=INK, fontsize=10, loc="left")
    style(ax); ax.grid(False, axis="y"); fig.tight_layout(); fig.savefig(os.path.join(OUT, "val_mae_karsilastirma.png"), dpi=150); plt.close(fig)

    # 2) Yaş grubuna göre MAE ve bias — iki ayrı panel (tek eksen kuralı), aynı seriler
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(GROUPS))
    series = [("E01_primary", g_mae["E01 ort"], g_bias["E01 ort"], "E01 (3 seed ort.)")] + \
             [(e, g_mae[f"{e} s42"], g_bias[f"{e} s42"], SHORT[e]) for e in order[1:]]
    for exp, m_, b_, lab in series:
        axs[0].plot(x, m_.values, color=COL[exp], marker=MARK[exp], lw=2, ms=6, label=lab, markeredgecolor="white")
        axs[1].plot(x, b_.values, color=COL[exp], marker=MARK[exp], lw=2, ms=6, label=lab, markeredgecolor="white")
    axs[1].axhline(0, color=INK2, lw=1)
    for ax, t, yl in [(axs[0], "MAE · yaş grubu", "MAE (yıl)"), (axs[1], "Ortalama sapma (tahmin − gerçek) · yaş grubu", "Sapma (yıl)")]:
        ax.set_xticks(x); ax.set_xticklabels(GROUPS); ax.set_xlabel("Yaş grubu", color=INK); ax.set_ylabel(yl, color=INK)
        ax.set_title(t, color=INK, fontsize=10, loc="left"); style(ax)
    axs[0].legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "yas_grubu_mae_bias.png"), dpi=150); plt.close(fig)

    # 3) Doğrulama MAE öğrenme eğrileri (küçük çoklu paneller)
    fig, axs = plt.subplots(2, 3, figsize=(12, 5.6), sharey=True)
    for ax, (exp, s) in zip(axs.ravel(), RUNS):
        ep = curves[(exp, s)]
        ax.plot(ep.epoch, ep.train_l1, color="#9c9c9c", lw=1.5, label="eğitim L1")
        ax.plot(ep.epoch, ep.val_mae, color=COL[exp], lw=2, label="doğrulama MAE")
        be = int(ep.val_mae.idxmin()); ax.scatter(ep.epoch[be], ep.val_mae[be], s=40, color=COL[exp], zorder=3, edgecolors="white")
        ax.set_title(f"{exp} · seed {s} · en iyi {ep.epoch[be]} ({ep.val_mae[be]:.2f})", color=INK, fontsize=9, loc="left")
        ax.set_ylim(4.5, 11); style(ax)
    axs[0, 0].legend(frameon=False, fontsize=8)
    for ax in axs[1]: ax.set_xlabel("Epoch", color=INK)
    for ax in axs[:, 0]: ax.set_ylabel("Yıl", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "ogrenme_egrileri_tumu.png"), dpi=150); plt.close(fig)

    # 4) Kalibrasyon: E01 seed 42 — tahmin vs yaş, yaş-bini ortalamaları
    p42 = preds[("E01_primary", 42)].pred.values
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.scatter(age, p42, s=8, color="#b6d5f8", edgecolors="none", label="val kayıtları")
    bins5 = np.arange(18, 95, 5); mid = (bins5[:-1] + bins5[1:]) / 2
    bm = [p42[(age >= a) & (age < b)].mean() if ((age >= a) & (age < b)).sum() >= 10 else np.nan for a, b in zip(bins5[:-1], bins5[1:])]
    ax.plot(mid, bm, color="#257de0", marker="o", lw=2, ms=6, markeredgecolor="white", label="5 yıllık yaş bini ortalaması")
    ax.plot([15, 95], [15, 95], color=INK2, lw=1, ls="--", label="ideal (y = x)")
    xs = np.array([15, 95]); ax.plot(xs, coef42["p~y: c"] + coef42["p~y: d"] * xs, color="#f47230", lw=2,
                                     label=f"doğrusal uyum p = {coef42['p~y: c']:.1f} + {coef42['p~y: d']:.2f}·yaş")
    ax.set_xlim(15, 95); ax.set_ylim(15, 95); ax.set_aspect("equal")
    ax.set_xlabel("Kronolojik yaş (yıl)", color=INK); ax.set_ylabel("Tahmin (yıl)", color=INK)
    ax.set_title("E01 seed 42 · doğrulama kalibrasyonu", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left"); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "kalibrasyon_E01_s42.png"), dpi=150); plt.close(fig)

    # ------------------------------------------------------------------ rapor
    T = lambda df: df.to_markdown()
    show = res.set_index(["deney", "seed"])[["pencere", "normalizasyon", "n_train", "val_MAE", "val_RMSE", "val_r", "val_eğim",
                                            "val_bias", "train_MAE_eval", "fark_val−train", "en_iyi_epoch", "epoch",
                                            "süre_dk", "tepe_VRAM_MB", "ckpt_MB"]].round(3)
    e01m = e01_sum.loc["val_MAE"]
    info = {"runs": res[["deney", "seed", "çalıştırma"]].values.tolist(), "n_boot": N_BOOT,
            "val_n": int(len(val_ref)), "val_patients": int(len(np.unique(pid)))}
    json.dump(info, open(os.path.join(OUT, "analiz_bilgisi.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rep = f"""# Faz 3 · Aşama 2 — Karşılaştırmalı Deney Raporu (yalnız train/validation)

- Kaynak: `src/compare_runs.py` · Doğrulama kümesi: fold 9, {len(val_ref)} kayıt / {len(np.unique(pid))} hasta (tüm deneylerde **aynı** kayıtlar, doğrulandı)
- **Test fold 10 hiçbir çalıştırmada ve bu analizde yüklenmedi.** Metrikler `best.pt` ağırlıklarıyla yeniden hesaplanmıştır.
- Eşleştirilmiş karşılaştırmalar: aynı val kayıtları üzerinde mutlak hata farkı, hasta düzeyinde küme bootstrap ({N_BOOT} tekrar, %95 GA).

## 1. Çalıştırma metrikleri
{T(show)}

## 2. E01 tekrarlanabilirlik (seed 42, 123, 2026; ortalama ± std, ddof=1)
{T(e01_sum.round(3))}

## 3. Eşleştirilmiş karşılaştırma (ΔMAE, yıl; negatif = E01'den iyi)
{T(cmp.round(3))}

## 4. Yaş gruplarına göre doğrulama MAE
{T(g_mae.round(2))}

## 5. Yaş gruplarına göre ortalama sapma (tahmin − gerçek)
{T(g_bias.round(2))}

## 6. Kalibrasyon analizi (E01, yalnız doğrulama; test kullanılmadı)
Seed 42 katsayıları: y ≈ {coef42['y~p: a']:.2f} + {coef42['y~p: b']:.3f}·p (ters regresyon); p ≈ {coef42['p~y: c']:.2f} + {coef42['p~y: d']:.3f}·yaş.

{T(cal_sum)}

Seed 42 — yaş grubuna göre MAE:
{T(cal_g)}

Seed 42 — yaş grubuna göre sapma:
{T(cal_gb)}

**ÖNEMLİ:** "İYİMSER (in-sample)" satırları katsayıları aynı val verisinden öğrenip aynı veride değerlendirir; **nihai performans değildir**,
yalnızca doğrusal kalibrasyonun teorik etkisini gösterir. "Çapraz uyum" satırları val içinde hasta-gruplu 5 kat ayrımıyla daha dürüst bir
tahmindir, ancak val aynı zamanda model seçiminde kullanıldığından yine bağımsız değildir.

## 7. Şekiller
`val_mae_karsilastirma.png`, `yas_grubu_mae_bias.png`, `ogrenme_egrileri_tumu.png`, `kalibrasyon_E01_s42.png`
"""
    open(os.path.join(OUT, "karsilastirma_raporu.md"), "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
