"""
compare_age_balance.py
======================
E01 (referans) × E09 (yaş-ağırlıklı L1) × E10 (yaş-dengeli örnekleme), seed 42/123/2026, fold 9 karşılaştırması.
Ölçütler ve karar kuralı ÖNCEDEN sabitlendi: reports/age_bias_analysis/deney_protokolu_E09_E10.md §4.

* Yalnız train ve val (fold 1–9) kullanılır; fold 10 sinyali okunmaz (ECGStore.get bekçisi).
* Run klasörleri salt-okunur; çıktılar reports/experiments/age_balance_E09_E10/ altına.
* Fold 9 daha önce kullanılmıştır → sonuçlar keşifseldir.

    python src/compare_age_balance.py
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as ss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import age_balance as AB  # noqa: E402
import data as D  # noqa: E402

ROOT = D.PROJECT_ROOT
OUT = os.path.join(ROOT, "reports", "experiments", "age_balance_E09_E10")
EXPS = {"E01": "E01_primary", "E09": "E09_age_weighted_loss", "E10": "E10_age_balanced_sampling"}
SEEDS = [42, 123, 2026]
GROUPS = AB.GROUPS
N_BOOT = 2000
THR_MACRO, THR_OVERALL, THR_SLOPE = -0.40, 0.20, 0.05
COL = {"E01": "#666666", "E09": "#257de0", "E10": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

_orig_get = D.ECGStore.get


def _guarded_get(self, idx, window=D.PRIMARY_WINDOW):
    idx = np.asarray(idx, dtype=np.int64)
    if (self.meta.split.values[idx] == "test").any():
        raise RuntimeError("BEKÇİ: fold 10 sinyali istendi")
    return _orig_get(self, idx, window)


D.ECGStore.get = _guarded_get


def find_run(exp_dir, seed):
    c = sorted(glob.glob(os.path.join(ROOT, "runs", exp_dir, f"seed{seed}_*")))
    c = [r for r in c if os.path.exists(os.path.join(r, "summary.json"))]
    if not c:
        raise RuntimeError(f"{exp_dir} seed {seed}: tamamlanmış run yok")
    if len(c) > 1:      # aynı seed'in tekrar koşusu: yalnız bit düzeyinde aynıysa kabul, en erken run kullanılır
        def sig(r):     # epochs.csv'den süre sütunu hariç metrikler
            m = pd.read_csv(os.path.join(r, "epochs.csv"))[["train_l1", "val_mae", "val_rmse", "val_r", "val_bias", "lr"]]
            return [sha(os.path.join(r, f)) for f in ("best.pt", "val_predictions.csv")] + [m.to_csv(index=False)]
        ref = sig(c[0])
        for r in c[1:]:
            if sig(r) != ref:
                raise RuntimeError(f"{exp_dir} seed {seed}: tekrar koşuları farklı — durduruldu")
        DUPLICATES.append({"deney": exp_dir, "seed": seed, "kullanılan": os.path.relpath(c[0], ROOT),
                           "aynı_tekrarlar": [os.path.relpath(r, ROOT) for r in c[1:]]})
    return c[0]


DUPLICATES: list = []


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def style(ax, title=None, xl=None, yl=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    if title: ax.set_title(title, fontsize=10, color=INK, loc="left")
    if xl: ax.set_xlabel(xl, fontsize=9, color=INK2)
    if yl: ax.set_ylabel(yl, fontsize=9, color=INK2)


def run_metrics(age, pred, g):
    r = pred - age
    gm = np.array([np.abs(r[g == k]).mean() for k in range(7)])
    gb = np.array([r[g == k].mean() for k in range(7)])
    return {"MAE": np.abs(r).mean(), "RMSE": np.sqrt((r ** 2).mean()), "r": ss.pearsonr(age, pred)[0], "bias": r.mean(),
            "eğim_tahmin~yaş": np.polyfit(age, pred, 1)[0], "eğim_residual~yaş": np.polyfit(age, r, 1)[0],
            "makro_MAE": gm.mean(), "en_kötü_grup_MAE": gm.max(),
            **{f"MAE {GROUPS[k]}": gm[k] for k in range(7)}, **{f"bias {GROUPS[k]}": gb[k] for k in range(7)}}


def predict(model, store, idx, stats, cfg, dev):
    import torch
    from train import BatchIterator
    d = cfg["data"]
    it = BatchIterator(store, idx, stats, d["window"], d["normalization"], cfg["training"]["batch_size"], False)
    ps, ids = [], []
    model.eval()
    with torch.no_grad():
        for xb, _, b in it:
            ps.append(model(torch.from_numpy(xb).to(dev)).float().cpu().numpy()); ids.append(b)
    return np.concatenate(ids), np.concatenate(ps)


def main():
    import torch
    from models import build_model
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    store = D.ECGStore(); M = store.meta
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks = []

    def chk(name, ok, det=""):
        checks.append({"kontrol": name, "sonuç": "GEÇTİ" if bool(ok) else "KALDI", "ayrıntı": det})

    runs = {(e, s): find_run(d, s) for e, d in EXPS.items() for s in SEEDS}
    for dup in DUPLICATES:
        chk(f"{dup['deney']} s{dup['seed']}: bağımsız tam tekrar koşusu bit düzeyinde aynı (best.pt, tahmin, epochs)", True,
            f"kullanılan {dup['kullanılan']}; tekrar {dup['aynı_tekrarlar']}")
    json.dump(DUPLICATES, open(os.path.join(OUT, "tam_tekrar_kosulari.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ref_tr = np.load(os.path.join(runs[("E01", 42)], "train_idx.npy"))
    ref_va = np.load(os.path.join(runs[("E01", 42)], "val_idx.npy"))
    va_ecg = M.index.values[ref_va]
    age_v = M.age.values[ref_va]; g_v = AB.group_codes(age_v); pid_v = M.patient_id.values[ref_va]
    age_t = M.age.values[ref_tr]; g_t = AB.group_codes(age_t)
    chk("Referans train/val: train yalnız fold 1–8, val yalnız fold 9", set(M.strat_fold.values[ref_tr]) <= set(range(1, 9))
        and set(M.strat_fold.values[ref_va]) == {9})
    chk("Train ∩ val hasta kesişimi boş", not set(M.patient_id.values[ref_tr]) & set(pid_v))

    rows, preds, curves, train_grp = [], {}, {}, []
    bal_hash = {}
    for (e, s), rd in runs.items():
        cfg = json.load(open(os.path.join(rd, "config.json"), encoding="utf-8"))
        summ = json.load(open(os.path.join(rd, "summary.json")))
        ep = pd.read_csv(os.path.join(rd, "epochs.csv"))
        tr, va = np.load(os.path.join(rd, "train_idx.npy")), np.load(os.path.join(rd, "val_idx.npy"))
        chk(f"{e} s{s}: train_idx/val_idx = E01 referansı", np.array_equal(tr, ref_tr) and np.array_equal(va, ref_va))
        stats = json.load(open(os.path.join(rd, "norm_stats.json")))
        ref_stats = json.load(open(os.path.join(runs[("E01", s)], "norm_stats.json")))
        chk(f"{e} s{s}: normalizasyon istatistikleri = E01 (ön-işleme sabit)",
            all(np.allclose(stats[k], ref_stats[k], rtol=0, atol=0) for k in ("per_lead_mean", "per_lead_std")))
        if e != "E01":
            mode = "weighted_loss" if e == "E09" else "balanced_sampler"
            chk(f"{e} s{s}: config'te yalnız ilgili özellik etkin",
                ("age_weighting" in cfg["optim"]) == (e == "E09") and ("sampler" in cfg["training"]) == (e == "E10"))
            bal = json.load(open(os.path.join(rd, "age_balance.json"), encoding="utf-8"))
            bal_hash[(e, s)] = hashlib.sha1(json.dumps(bal["w_g"]).encode()).hexdigest()
            chk(f"{e} s{s}: ağırlıklar train_idx'ten (sha1 eşleşmesi)",
                bal["train_idx_sha1"] == hashlib.sha1(np.sort(ref_tr.astype(np.int64)).tobytes()).hexdigest())
            g = json.load(open(os.path.join(rd, "guard_report.json")))
            chk(f"{e} s{s}: bekçi — fold 10 satırı okunmadı", g["test_rows_read"] == 0 and 10 not in g["folds_read"], str(g))
            bl = pd.read_csv(os.path.join(rd, "balance_log.csv"))
            chk(f"{e} s{s}: her epoch val hasta kesişimi 0", (bl.val_patient_overlap == 0).all() and len(bl) == len(ep))
            meta_r = json.load(open(os.path.join(rd, "run_meta.json")))
            chk(f"{e} s{s}: balance_mode doğru", meta_r["balance_mode"] == mode)
            dur = meta_r["duration_min"]
        else:
            dur = round(ep.sec.sum() / 60, 2)
            chk(f"E01 s{s}: korunan checkpoint (best.pt) okunabilir", os.path.getsize(os.path.join(rd, "best.pt")) > 0)
        vp = pd.read_csv(os.path.join(rd, "val_predictions.csv")).set_index("ecg_id").loc[va_ecg]
        assert np.allclose(vp.age.values, age_v)
        # yeniden üretim: best.pt → val tahmini; ayrıca train tahmini (grup bazlı train–val farkı)
        model = build_model(cfg).to(dev)
        model.load_state_dict(torch.load(os.path.join(rd, "best.pt"), map_location=dev, weights_only=True))
        iv, pv = predict(model, store, ref_va, stats, cfg, dev)
        it_, pt = predict(model, store, ref_tr, stats, cfg, dev)
        assert np.array_equal(iv, ref_va) and np.array_equal(it_, ref_tr)
        diff = float(np.abs(pv - vp.pred.values).max())
        chk(f"{e} s{s}: best.pt ile val tahmini yeniden üretildi", diff < 1e-3, f"maks fark {diff:.2e}")
        preds[(e, s)] = vp.pred.values
        m = run_metrics(age_v, vp.pred.values, g_v)
        mt = run_metrics(age_t, pt, g_t)
        rows.append({"deney": e, "seed": s, "run": os.path.relpath(rd, ROOT), "best_epoch": summ["best_epoch"],
                     "epochs_run": summ["epochs_run"], "süre_dk": dur, "best_val_mae_summary": summ["best_val_mae"],
                     "train_MAE(best.pt)": mt["MAE"], **m})
        for k in range(7):
            train_grp.append({"deney": e, "seed": s, "yaş_grubu": GROUPS[k], "train_MAE": mt[f"MAE {GROUPS[k]}"],
                              "val_MAE": m[f"MAE {GROUPS[k]}"], "fark_val−train": m[f"MAE {GROUPS[k]}"] - mt[f"MAE {GROUPS[k]}"]})
        curves[(e, s)] = ep
        chk(f"{e} s{s}: yeniden hesaplanan MAE = summary", abs(m["MAE"] - summ["best_val_mae"]) < 1e-3)
        del model; torch.cuda.empty_cache() if dev.type == "cuda" else None
    for e in ("E09", "E10"):
        chk(f"{e}: üç seed'de ağırlık tablosu aynı", len({bal_hash[(e, s)] for s in SEEDS}) == 1)
    chk("E09 ve E10 aynı hedef dağılım/ağırlıkları kullandı", bal_hash[("E09", 42)] == bal_hash[("E10", 42)])

    per = pd.DataFrame(rows)
    per.round(4).to_csv(os.path.join(OUT, "run_bazli_metrikler.csv"), index=False)
    tg = pd.DataFrame(train_grp)
    tg_m = tg.groupby(["deney", "yaş_grubu"]).mean(numeric_only=True).drop(columns="seed").round(3)
    tg_m.to_csv(os.path.join(OUT, "grup_train_val_farki.csv"))

    metric_cols = ["MAE", "RMSE", "r", "bias", "eğim_tahmin~yaş", "eğim_residual~yaş", "makro_MAE", "en_kötü_grup_MAE"] + \
                  [f"MAE {g}" for g in GROUPS] + [f"bias {g}" for g in GROUPS] + ["best_epoch", "süre_dk", "train_MAE(best.pt)"]
    agg = per.groupby("deney")[metric_cols].agg(["mean", "std"])
    agg.round(4).to_csv(os.path.join(OUT, "deney_ozet_3seed.csv"))

    # ---------------------------------------------------- hasta-kümeli bootstrap (3-seed ortalaması farkları)
    rng = np.random.default_rng(2026)
    upid, inv = np.unique(pid_v, return_inverse=True)
    Wb = np.stack([np.bincount(rng.integers(0, len(upid), len(upid)), minlength=len(upid))[inv] for _ in range(N_BOOT)]).astype(float)
    G = np.stack([(g_v == k).astype(float) for k in range(7)])                  # 7 × n

    def boot_stats(e):
        mac, ov, gmae, gbias, slope = [], [], [], [], []
        for s in SEEDS:
            r = preds[(e, s)] - age_v; a = np.abs(r)
            ov.append(Wb @ a / Wb.sum(1))
            den = Wb @ G.T                                                      # B × 7
            gm = (Wb @ (G * a).T) / den; gb = (Wb @ (G * r).T) / den
            gmae.append(gm); gbias.append(gb); mac.append(gm.mean(1))
            xm = (Wb @ age_v) / Wb.sum(1); rm = (Wb @ r) / Wb.sum(1)
            cov = (Wb @ (age_v * r)) / Wb.sum(1) - xm * rm; var = (Wb @ age_v ** 2) / Wb.sum(1) - xm ** 2
            slope.append(cov / var)
        return {"makro": np.mean(mac, 0), "genel": np.mean(ov, 0), "gmae": np.mean(gmae, 0), "gbias": np.mean(gbias, 0),
                "eğim": np.mean(slope, 0)}

    B = {e: boot_stats(e) for e in EXPS}
    pt_ = per.groupby("deney")[metric_cols].mean()
    drows = []
    for e in ("E09", "E10"):
        def ci(x):
            return np.percentile(x, 2.5), np.percentile(x, 97.5)
        dm = B[e]["makro"] - B["E01"]["makro"]; do = B[e]["genel"] - B["E01"]["genel"]
        ds = np.abs(B[e]["eğim"]) - np.abs(B["E01"]["eğim"])
        d_mac = pt_.loc[e, "makro_MAE"] - pt_.loc["E01", "makro_MAE"]
        d_ov = pt_.loc[e, "MAE"] - pt_.loc["E01", "MAE"]
        d_sl = abs(pt_.loc[e, "eğim_residual~yaş"]) - abs(pt_.loc["E01", "eğim_residual~yaş"])
        seed_d = [per[(per.deney == e) & (per.seed == s)].makro_MAE.item() - per[(per.deney == "E01") & (per.seed == s)].makro_MAE.item()
                  for s in SEEDS]
        crit1 = d_mac <= THR_MACRO; crit2 = ci(dm)[1] < 0; crit3 = d_ov <= THR_OVERALL
        drows.append({"deney": e, "Δ_makro_MAE": d_mac, "Δ_makro_GA_alt": ci(dm)[0], "Δ_makro_GA_üst": ci(dm)[1],
                      "Δ_makro_seed42": seed_d[0], "Δ_makro_seed123": seed_d[1], "Δ_makro_seed2026": seed_d[2],
                      "Δ_genel_MAE": d_ov, "Δ_genel_GA_alt": ci(do)[0], "Δ_genel_GA_üst": ci(do)[1],
                      "Δ_|eğim|": d_sl, "Δ_|eğim|_GA_alt": ci(ds)[0], "Δ_|eğim|_GA_üst": ci(ds)[1],
                      "ölçüt1_Δmakro≤−0.40": crit1, "ölçüt2_GA_üst<0": crit2, "ölçüt3_Δgenel≤+0.20": crit3,
                      "ikincil_|eğim|_≥0.05_azaldı": d_sl <= -THR_SLOPE,
                      "karar": "UMUT VERİCİ" if (crit1 and crit2 and crit3) else "eşik karşılanmadı"})
        grp = []
        for k, gname in enumerate(GROUPS):
            dg = B[e]["gmae"][:, k] - B["E01"]["gmae"][:, k]; db = B[e]["gbias"][:, k] - B["E01"]["gbias"][:, k]
            grp.append({"deney": e, "yaş_grubu": gname,
                        "E01_MAE": pt_.loc["E01", f"MAE {gname}"], f"{e}_MAE": pt_.loc[e, f"MAE {gname}"],
                        "Δ_MAE": pt_.loc[e, f"MAE {gname}"] - pt_.loc["E01", f"MAE {gname}"], "Δ_MAE_GA_alt": ci(dg)[0], "Δ_MAE_GA_üst": ci(dg)[1],
                        "E01_bias": pt_.loc["E01", f"bias {gname}"], f"{e}_bias": pt_.loc[e, f"bias {gname}"],
                        "Δ_bias": pt_.loc[e, f"bias {gname}"] - pt_.loc["E01", f"bias {gname}"], "Δ_bias_GA_alt": ci(db)[0], "Δ_bias_GA_üst": ci(db)[1]})
        pd.DataFrame(grp).round(3).to_csv(os.path.join(OUT, f"grup_farklari_{e}_vs_E01.csv"), index=False)
    dec = pd.DataFrame(drows)
    dec.round(4).to_csv(os.path.join(OUT, "karar_tablosu.csv"), index=False)

    # ---------------------------------------------------- E10: çoklu kayıtlı hastaların örneklenme sıklığı
    m_tr = M.iloc[ref_tr]
    k_pat = m_tr.groupby("patient_id").size()
    samp_rows = []
    for s in SEEDS:
        rd = runs[("E10", s)]
        bal = json.load(open(os.path.join(rd, "age_balance.json"), encoding="utf-8"))
        n_ep = json.load(open(os.path.join(rd, "summary.json")))["epochs_run"]

        class _FS:  # sinyal okumayan depo: çekimleri yeniden üretmek için
            meta = M
            def get(self, idx, window=None):
                return np.zeros((len(idx), 800, 12), np.float32)
        it = AB.AgeBalancedBatchIterator(_FS(), ref_tr, {"per_lead_mean": [0] * 12, "per_lead_std": [1] * 12,
                                                          "global_mean": 0, "global_std": 1},
                                         "crop8s", "per_lead_dataset", 256, bal, s)
        cnt = np.zeros(len(ref_tr), np.int64)
        for _ in range(n_ep):
            draws = np.concatenate([b for _, _, b in it])
            cnt += np.bincount(np.searchsorted(ref_tr, draws), minlength=len(ref_tr)) if np.all(np.diff(ref_tr) > 0) else 0
        bl = pd.read_csv(os.path.join(rd, "balance_log.csv"))
        chk(f"E10 s{s}: çekimler yeniden üretildi (epoch SHA-1'leri eşleşti)",
            [e_["draw_sha1"] for e_ in it.epoch_log] == bl.draw_sha1.tolist(), f"{n_ep} epoch")
        per_pat = pd.Series(cnt, index=m_tr.patient_id.values).groupby(level=0).sum() / n_ep
        for kk, lab in ((1, "1 kayıt"), (2, "2 kayıt"), (3, "3–4 kayıt"), (5, "≥5 kayıt")):
            sel = k_pat.index[(k_pat >= kk) & (k_pat < {1: 2, 2: 3, 3: 5, 5: 999}[kk])]
            samp_rows.append({"seed": s, "hasta_kayıt_sayısı": lab, "hasta": len(sel),
                              "E01_görülme/epoch": k_pat.loc[sel].mean(),
                              "E10_çekim/epoch_ort": per_pat.loc[sel].mean(), "E10_çekim/epoch_maks": per_pat.loc[sel].max(),
                              "E10_hiç_görülmeyen_epoch_oranı_%": np.nan})
        rec_rate = cnt / n_ep
        samp_rows.append({"seed": s, "hasta_kayıt_sayısı": "TÜM kayıtlar", "hasta": int(k_pat.size), "E01_görülme/epoch": 1.0,
                          "E10_çekim/epoch_ort": rec_rate.mean(), "E10_çekim/epoch_maks": rec_rate.max(),
                          "E10_hiç_görülmeyen_epoch_oranı_%": 100 * bl.unique_records.rsub(len(ref_tr)).mean() / len(ref_tr)})
        top_share = per_pat.sort_values(ascending=False)
        samp_rows.append({"seed": s, "hasta_kayıt_sayısı": "çekimlerin %'si: en çok çekilen %1 hasta",
                          "hasta": int(np.ceil(0.01 * len(top_share))), "E01_görülme/epoch":
                          100 * k_pat.sort_values(ascending=False).head(int(np.ceil(0.01 * len(k_pat)))).sum() / k_pat.sum(),
                          "E10_çekim/epoch_ort": 100 * top_share.head(int(np.ceil(0.01 * len(top_share)))).sum() / top_share.sum(),
                          "E10_çekim/epoch_maks": np.nan, "E10_hiç_görülmeyen_epoch_oranı_%": np.nan})
    samp = pd.DataFrame(samp_rows).round(3)
    samp.to_csv(os.path.join(OUT, "E10_coklu_kayit_orneklenme.csv"), index=False)

    # ---------------------------------------------------- tekrarlanabilirlik: kısa yeniden koşular (varsa)
    rep_rows = []
    for e, d in EXPS.items():
        for rd in sorted(glob.glob(os.path.join(ROOT, "runs", "_regression", d, "seed42_*"))):
            a = pd.read_csv(os.path.join(rd, "epochs.csv")); b = curves[(e, 42)].iloc[:len(a)]
            cols = ["train_l1", "val_mae", "val_rmse", "val_r", "val_bias"]
            same = bool((a[cols].values == b[cols].values).all())
            rep_rows.append({"deney": e, "kısa_koşu": os.path.relpath(rd, ROOT), "epoch": len(a), "birebir_aynı": same,
                             "maks_fark": float(np.abs(a[cols].values - b[cols].values).max())})
            chk(f"{e} s42: {len(a)} epoch'luk yeniden koşu birebir aynı", same)
    pd.DataFrame(rep_rows).to_csv(os.path.join(OUT, "tekrarlanabilirlik_kisa_kosular.csv"), index=False)

    # ---------------------------------------------------- şekiller
    x = np.arange(7)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for j, (key, lab) in enumerate((("MAE", "MAE (yıl)"), ("bias", "bias (yıl)"))):
        ax = axs[j]
        for i, e in enumerate(EXPS):
            vals = np.array([[per[(per.deney == e) & (per.seed == s)][f"{key} {g}"].item() for g in GROUPS] for s in SEEDS])
            off = (i - 1) * 0.22
            ax.vlines(x + off, vals.min(0), vals.max(0), color=COL[e], lw=2, alpha=0.6)
            ax.plot(x + off, vals.mean(0), "o", color=COL[e], ms=7, label=f"{e} (3 seed ort., çizgi: min–maks)")
        if key == "bias":
            ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(x, GROUPS); ax.legend(frameon=False, fontsize=8)
        style(ax, f"Yaş grubuna göre {key} — fold 9", "yaş grubu", lab)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "grup_mae_bias_E01_E09_E10.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for e in EXPS:
        d = per[per.deney == e]
        ax.scatter(d.MAE, d.makro_MAE, s=60, color=COL[e], label=e, zorder=3, edgecolor="white", lw=1.5)
        for _, r in d.iterrows():
            ax.annotate(f"s{r.seed}", (r.MAE, r.makro_MAE), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK2)
    e01 = pt_.loc["E01"]
    ax.axhline(e01.makro_MAE + THR_MACRO, color=INK2, ls="--", lw=1); ax.axvline(e01.MAE + THR_OVERALL, color=INK2, ls=":", lw=1)
    ax.text(ax.get_xlim()[0], e01.makro_MAE + THR_MACRO, " makro eşiği (E01 ort. −0.40)", fontsize=7, color=INK2, va="bottom")
    ax.text(e01.MAE + THR_OVERALL, ax.get_ylim()[1], " genel MAE sınırı\n (E01 ort. +0.20)", fontsize=7, color=INK2, va="top")
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Genel MAE – makro MAE (her nokta bir seed)", "genel MAE (yıl)", "makro MAE (yıl)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "genel_vs_makro_mae.png"), dpi=150); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for j, s in enumerate(SEEDS):
        for e in EXPS:
            c = curves[(e, s)]; axs[j].plot(c.epoch, c.val_mae, color=COL[e], lw=2, label=e)
            be = int(per[(per.deney == e) & (per.seed == s)].best_epoch.item())
            axs[j].plot(be, c.val_mae[c.epoch == be].item(), "o", color=COL[e], ms=7)
        axs[j].legend(frameon=False, fontsize=8)
        style(axs[j], f"Seed {s}: val MAE (nokta = en iyi epoch)", "epoch", "val MAE (yıl)" if j == 0 else None)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "ogrenme_egrileri.png"), dpi=150); plt.close(fig)

    t_chk = pd.DataFrame(checks)
    t_chk.to_csv(os.path.join(OUT, "butunluk_kontrolleri.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50)
    print(per.round(3).to_string()); print(agg.round(3).T.to_string()); print(dec.round(3).T.to_string())
    for e in ("E09", "E10"):
        print(pd.read_csv(os.path.join(OUT, f"grup_farklari_{e}_vs_E01.csv")).to_string())
    print(tg_m.to_string()); print(samp.to_string()); print(pd.DataFrame(rep_rows).to_string())
    print(t_chk.to_string()); print("TÜM KONTROLLER:", (t_chk["sonuç"] == "GEÇTİ").all())


if __name__ == "__main__":
    main()
