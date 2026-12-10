"""
age_bias_analysis.py
====================
Yaşa bağlı hata analizi + kontrollü deney (E09 ağırlıklı loss, E10 dengeli örnekleme) tasarım ön hesapları.

SALT-OKUNUR analiz:
* EKG sinyal dizileri (X_*.npy) hiç açılmaz; yalnız metadata, E01 seed 42 indeksleri/tahminleri ve OOF tahminleri okunur.
* Fold 10 (test) satırları metadata okunurken parça parça ATILIR; hiçbir istatistik, sayım veya şekil fold 10 içermez.
* Hiçbir model eğitilmez/yüklenmez; checkpoint'ler yalnızca bütünlük için hash'lenir.
* Çıktılar yalnızca reports/age_bias_analysis/ altına yazılır.

    python src/age_bias_analysis.py
"""
from __future__ import annotations

import datetime as _dt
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reports", "age_bias_analysis")
FIG = os.path.join(OUT, "figures")
META = os.path.join(ROOT, "data", "processed", "v2", "metadata_v2.csv")
RUN = os.path.join(ROOT, "runs", "E01_primary", "seed42_20261130_180543")
OOF = os.path.join(ROOT, "reports", "calibration", "oof", "oof_tahminleri.csv")
BASE_CFG = os.path.join(ROOT, "configs", "base.json")

BINS = [18, 30, 40, 50, 60, 70, 80, 90]
GROUPS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
N_BOOT = 2000
N_SUB = 1000
TEST_FOLD = 10

C_TRAIN, C_VAL = "#257de0", "#f47230"     # doğrulanmış varsayılan paletin 1. ve 2. kategorik slotları
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FOLD9_NOTE = ("Fold 9 daha önce E01 erken durdurmasında, E01–E04 karşılaştırmasında ve OOF kalibrasyon değerlendirmesinde "
              "kullanılmıştır; bağımsız test performansı DEĞİLDİR.")


# ----------------------------------------------------------------------------- bütünlük yardımcıları
def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def protected_files():
    small = [META, os.path.join(ROOT, "data", "processed", "splits.csv"),
             os.path.join(ROOT, "data", "processed", "metadata.csv"),
             os.path.join(ROOT, "data", "processed", "v2", "manifest_v2_sha256.csv"), BASE_CFG]
    small += sorted(glob.glob(os.path.join(ROOT, "configs", "experiments", "*.json")))
    small += sorted(glob.glob(os.path.join(ROOT, "runs", "E0*", "*", "*")))           # checkpoint, indeks, tahminler
    small += sorted(glob.glob(os.path.join(ROOT, "reports", "calibration", "oof", "*")))
    small += sorted(p for p in glob.glob(os.path.join(ROOT, "runs", "OOF_E01", "**", "*"), recursive=True)
                    if os.path.isfile(p))
    big = sorted(glob.glob(os.path.join(ROOT, "data", "processed", "*.npy")) +
                 glob.glob(os.path.join(ROOT, "data", "processed", "v2", "*.npy")))
    return small, big


def snapshot():
    small, big = protected_files()
    rows = [{"dosya": os.path.relpath(p, ROOT), "yöntem": "sha256", "değer": sha256(p)} for p in small]
    rows += [{"dosya": os.path.relpath(p, ROOT), "yöntem": "boyut+mtime (sinyal dizisi açılmadı)",
              "değer": f"{os.path.getsize(p)}|{os.path.getmtime(p):.0f}"} for p in big]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- veri (fold 10 okunurken atılır)
def load_meta_no_test() -> pd.DataFrame:
    cols = ["ecg_id", "idx", "patient_id", "age", "sex", "strat_fold", "split", "pacing_class"]
    parts = []
    for c in pd.read_csv(META, usecols=cols, chunksize=2000):
        parts.append(c[(c.strat_fold != TEST_FOLD) & (c.split != "test")])   # fold 10 satırları burada bırakılır
    m = pd.concat(parts, ignore_index=True)
    assert (m.strat_fold != TEST_FOLD).all() and set(m.split) <= {"train", "val"}
    return m


def age_group(a):
    return pd.Categorical(pd.cut(a, BINS, labels=GROUPS, right=False), categories=GROUPS, ordered=True)


def describe_age(a: pd.Series) -> dict:
    q = np.percentile(a, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    d = {"n": len(a), "ortalama": a.mean(), "medyan": a.median(), "std": a.std(ddof=1), "min": a.min(), "max": a.max(),
         "çarpıklık": ss.skew(a), "basıklık": ss.kurtosis(a)}
    d.update({f"P{p}": v for p, v in zip([1, 5, 10, 25, 50, 75, 90, 95, 99], q)})
    return d


def cluster_boot(df, fn, n=N_BOOT, seed=0):
    """Hasta-kümeli bootstrap (hastanın tüm kayıtları birlikte çekilir)."""
    rng = np.random.default_rng(seed)
    pids = df.patient_id.unique()
    by = {p: g.index.values for p, g in df.groupby("patient_id")}
    out = []
    for _ in range(n):
        s = rng.choice(pids, len(pids), replace=True)
        out.append(fn(df.loc[np.concatenate([by[p] for p in s])]))
    return np.asarray(out)


def style(ax, title=None, xl=None, yl=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    if title: ax.set_title(title, fontsize=10, color=INK, loc="left")
    if xl: ax.set_xlabel(xl, fontsize=9, color=INK2)
    if yl: ax.set_ylabel(yl, fontsize=9, color=INK2)


def savefig(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIG, name), dpi=150); plt.close(fig)


def md(df, **kw):
    return df.to_markdown(**kw)


# ----------------------------------------------------------------------------- ana akış
def main():
    os.makedirs(FIG, exist_ok=True)
    t0 = _dt.datetime.now()
    snap_before = snapshot()

    cfg = json.load(open(BASE_CFG, encoding="utf-8"))
    excluded = [int(k) for k in cfg["data"]["excluded_ecg_ids"]]
    m = load_meta_no_test()
    tr_idx = np.load(os.path.join(RUN, "train_idx.npy")); va_idx = np.load(os.path.join(RUN, "val_idx.npy"))
    by_idx = m.set_index("idx")
    # E01 kapsamını yeniden kur ve çalışmanın gerçekte kullandığı indekslerle karşılaştır
    scope_ok = (m.pacing_class != "definite") & (~m.ecg_id.isin(excluded))
    exp_tr = np.sort(m.idx[scope_ok & (m.split == "train")].values)
    exp_va = np.sort(m.idx[scope_ok & (m.split == "val")].values)
    tr = by_idx.loc[tr_idx].reset_index(); va = by_idx.loc[va_idx].reset_index()   # KeyError → fold 10 indeksi demektir
    tr["set"], va["set"] = "train", "val"
    for d in (tr, va):
        d["grup"] = age_group(d.age)

    checks = []
    def chk(name, ok, detail=""):
        checks.append({"kontrol": name, "sonuç": "GEÇTİ" if bool(ok) else "KALDI", "ayrıntı": detail})

    chk("Okunan metadata'da fold 10 / test satırı yok", (m.strat_fold != 10).all() and "test" not in set(m.split),
        "fold 10 satırları CSV okunurken parça bazında atıldı; sayılmadı/özetlenmedi")
    chk("Sinyal dizileri (X_*.npy) açılmadı", True, "betik yalnız metadata/indeks/tahmin dosyası okur")
    chk("E01 s42 train_idx = yeniden kurulan train kapsamı", np.array_equal(np.sort(tr_idx), exp_tr), f"n={len(tr_idx)}")
    chk("E01 s42 val_idx = yeniden kurulan val kapsamı", np.array_equal(np.sort(va_idx), exp_va), f"n={len(va_idx)}")
    chk("train_idx yalnız fold 1–8", set(tr.strat_fold) <= set(range(1, 9)), str(sorted(set(tr.strat_fold))))
    chk("val_idx yalnız fold 9", set(va.strat_fold) == {9})
    chk("train ∩ val kayıt kesişimi boş", len(set(tr.ecg_id) & set(va.ecg_id)) == 0)
    chk("train ∩ val hasta kesişimi boş", len(set(tr.patient_id) & set(va.patient_id)) == 0)
    chk("Kesin pacing ve 12591 kapsam dışı", (~pd.concat([tr, va]).pacing_class.eq("definite")).all()
        and not pd.concat([tr, va]).ecg_id.isin(excluded).any())

    # ================================================================ AŞAMA 1 — yaş dağılımı
    both = pd.concat([tr, va], ignore_index=True)
    rows = []
    for (s, g), d in both.groupby(["set", "grup"], observed=False):
        rpp = d.groupby("patient_id").size()
        rows.append({"küme": s, "yaş_grubu": g, "kayıt": len(d), "benzersiz_hasta": d.patient_id.nunique(),
                     "kayıt_oranı_%": 100 * len(d) / (both.set == s).sum(),
                     "hasta_başı_kayıt_ort": rpp.mean() if len(rpp) else np.nan,
                     "hasta_başı_kayıt_maks": rpp.max() if len(rpp) else np.nan,
                     "çok_kayıtlı_hasta_%": 100 * (rpp > 1).mean() if len(rpp) else np.nan,
                     "çok_kayıtlı_hastalardan_gelen_kayıt_%": 100 * rpp[rpp > 1].sum() / len(d) if len(d) else np.nan})
    t_groups = pd.DataFrame(rows).round(3)
    t_groups.to_csv(os.path.join(OUT, "a1_yas_grubu_kayit_hasta.csv"), index=False)

    # hasta başına toplam EKG sayısı (küme içi, tüm gruplar) → hastanın ilk kaydındaki yaş grubuna göre
    prow = []
    for s, d in both.groupby("set"):
        p = d.sort_values("age").groupby("patient_id").agg(n_ekg=("ecg_id", "size"), ilk_yas=("age", "min"),
                                                            yas_araligi=("age", lambda a: a.max() - a.min()),
                                                            grup_sayisi=("grup", "nunique"))
        p["grup"] = age_group(p.ilk_yas); p["set"] = s; prow.append(p.reset_index())
    pat = pd.concat(prow, ignore_index=True)
    t_rpp = (pat.groupby(["set", "grup"], observed=False).n_ekg.value_counts().unstack(fill_value=0)
             .rename(columns=lambda c: f"{c}_EKG").reset_index())
    t_rpp.to_csv(os.path.join(OUT, "a1_hasta_basi_ekg_dagilimi.csv"), index=False)
    t_rpp_all = pat.groupby("set").n_ekg.value_counts().unstack(fill_value=0)
    multi_group_pat = pat.groupby("set").apply(lambda d: int((d.grup_sayisi > 1).sum()), include_groups=False)

    t_desc = pd.DataFrame({
        "train (kayıt)": describe_age(tr.age), "val (kayıt)": describe_age(va.age),
        "train (hasta, ort. yaş)": describe_age(tr.groupby("patient_id").age.mean()),
        "val (hasta, ort. yaş)": describe_age(va.groupby("patient_id").age.mean())}).T.round(3)
    t_desc.to_csv(os.path.join(OUT, "a1_yas_tanimlayici.csv"))

    # train–val farkı
    ct = pd.crosstab(both.set, both.grup)
    chi2, chi_p, _, _ = ss.chi2_contingency(ct.values)
    ks = ss.ks_2samp(tr.age, va.age)
    wd = ss.wasserstein_distance(tr.age, va.age)
    pr = ct.div(ct.sum(1), axis=0) * 100
    t_diff = pd.DataFrame({"train_%": pr.loc["train"], "val_%": pr.loc["val"],
                           "fark_(val−train)_puan": pr.loc["val"] - pr.loc["train"]}).round(3)
    t_diff.index.name = "yaş_grubu"
    t_diff.to_csv(os.path.join(OUT, "a1_train_val_fark.csv"))
    dist_tests = pd.DataFrame([
        {"test": "Ki-kare (7 grup × 2 küme)", "istatistik": chi2, "p": chi_p, "not": "kayıt düzeyi; hasta içi bağımlılık yok sayılır"},
        {"test": "Kolmogorov–Smirnov (yaş)", "istatistik": ks.statistic, "p": ks.pvalue, "not": "kayıt düzeyi"},
        {"test": "Wasserstein-1 (yıl)", "istatistik": wd, "p": np.nan, "not": "dağılımlar arası ortalama taşıma mesafesi"},
        {"test": "Ortalama farkı val−train (yıl)", "istatistik": va.age.mean() - tr.age.mean(), "p": np.nan, "not": ""},
    ]).round(5)
    dist_tests.to_csv(os.path.join(OUT, "a1_dagilim_testleri.csv"), index=False)

    # şekil A1: yaş histogramı (yoğunluk; tek eksen) + grup oranları
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    b = np.arange(18, 91, 2)
    axs[0].hist(tr.age, bins=b, density=True, color=C_TRAIN, alpha=0.55, label=f"train (n={len(tr)})", edgecolor="white", lw=0.5)
    axs[0].hist(va.age, bins=b, density=True, histtype="step", color=C_VAL, lw=2, label=f"val (n={len(va)})")
    axs[0].legend(frameon=False, fontsize=8); style(axs[0], "Yaş dağılımı (kayıt, yoğunluk)", "yaş (yıl)", "yoğunluk")
    x = np.arange(len(GROUPS)); w = 0.38
    axs[1].bar(x - w / 2 - 0.01, pr.loc["train"], w, color=C_TRAIN, label="train")
    axs[1].bar(x + w / 2 + 0.01, pr.loc["val"], w, color=C_VAL, label="val")
    axs[1].set_xticks(x, GROUPS); axs[1].legend(frameon=False, fontsize=8)
    style(axs[1], "Yaş grubu oranları", "yaş grubu", "kayıt %")
    savefig(fig, "a1_yas_dagilimi_train_val.png")

    # ================================================================ AŞAMA 2 — fold 9 hata analizi
    vp = pd.read_csv(os.path.join(RUN, "val_predictions.csv"))
    chk("val_predictions kayıt kümesi = val_idx", set(vp.ecg_id) == set(va.ecg_id) and len(vp) == len(va), f"n={len(vp)}")
    v = va.merge(vp[["ecg_id", "pred", "age"]].rename(columns={"age": "age_pred_file"}), on="ecg_id")
    chk("Tahmin dosyasındaki yaş = metadata yaşı", np.allclose(v.age, v.age_pred_file))
    v["res"] = v.pred - v.age; v["ae"] = v.res.abs()
    v = v.reset_index(drop=True)

    def mets(d):
        r = d.pred - d.age
        return {"n": len(d), "hasta": d.patient_id.nunique(), "MAE": r.abs().mean(), "RMSE": np.sqrt((r ** 2).mean()),
                "bias": r.mean(), "medyan_AE": r.abs().median(), "P90_AE": r.abs().quantile(0.9),
                "ort_gerçek": d.age.mean(), "ort_tahmin": d.pred.mean()}
    overall = mets(v)
    overall.update({"r": ss.pearsonr(v.age, v.pred)[0], "eğim_tahmin~yaş": np.polyfit(v.age, v.pred, 1)[0],
                    "kayıt_kontrolü_MAE_summary": json.load(open(os.path.join(RUN, "summary.json")))["best_val_mae"]})
    chk("Yeniden hesaplanan MAE = summary.json best_val_mae", abs(overall["MAE"] - overall["kayıt_kontrolü_MAE_summary"]) < 1e-3,
        f"{overall['MAE']:.4f} vs {overall['kayıt_kontrolü_MAE_summary']:.4f}")

    boot_idx = {}
    grows = []
    for g, d in v.groupby("grup", observed=False):
        r = mets(d)
        bt = cluster_boot(d.reset_index(drop=True), lambda x: (x.ae.mean(), x.res.mean(), np.sqrt((x.res ** 2).mean())),
                          seed=GROUPS.index(g))
        r.update({"yaş_grubu": g, "MAE_CI_alt": np.percentile(bt[:, 0], 2.5), "MAE_CI_üst": np.percentile(bt[:, 0], 97.5),
                  "bias_CI_alt": np.percentile(bt[:, 1], 2.5), "bias_CI_üst": np.percentile(bt[:, 1], 97.5),
                  "RMSE_CI_alt": np.percentile(bt[:, 2], 2.5), "RMSE_CI_üst": np.percentile(bt[:, 2], 97.5)})
        grows.append(r)
    t_err = pd.DataFrame(grows).set_index("yaş_grubu").round(3)
    t_err.to_csv(os.path.join(OUT, "a2_fold9_yas_grubu_hata.csv"))
    macro_mae = t_err.MAE.mean(); worst = t_err.MAE.idxmax()

    # yaş–residual ilişkisi
    lr = ss.linregress(v.age, v.res)
    sp = ss.spearmanr(v.age, v.res)
    b5 = np.arange(18, 91, 5)
    v["b5"] = pd.cut(v.age, b5, right=False)
    t_bin = v.groupby("b5", observed=True).agg(n=("res", "size"), ort_residual=("res", "mean"),
                                               medyan_residual=("res", "median"), MAE=("ae", "mean")).round(3)
    t_bin.index = t_bin.index.astype(str); t_bin.index.name = "yaş_aralığı_5y"
    t_bin.to_csv(os.path.join(OUT, "a2_fold9_5yil_residual.csv"))
    # tahmine göre koşullu (E[yaş|tahmin]) yanlılık: yaşa göre gruplamanın yapısal etkisini ayırmak için
    v["pb"] = pd.cut(v.pred, b5, right=False)
    t_predbin = v.groupby("pb", observed=True).agg(n=("res", "size"), ort_residual=("res", "mean"), MAE=("ae", "mean")).round(3)
    t_predbin.index = t_predbin.index.astype(str); t_predbin.index.name = "tahmin_aralığı_5y"
    t_predbin.to_csv(os.path.join(OUT, "a2_fold9_tahmine_gore_residual.csv"))
    lr_pred = ss.linregress(v.pred, v.age - v.pred)

    # hasta bazlı
    n_rec = v.groupby("patient_id").size()
    v["hasta_kayıt"] = v.patient_id.map(n_rec)
    pa = v.groupby("patient_id").agg(n=("ae", "size"), hasta_MAE=("ae", "mean"), hasta_bias=("res", "mean"),
                                     ort_yas=("age", "mean")).reset_index()
    pa["grup"] = age_group(pa.ort_yas)
    pa.to_csv(os.path.join(OUT, "a2_fold9_hasta_bazli_hata.csv"), index=False)
    pat_weighted_mae = pa.hasta_MAE.mean()
    single, multi = v[v.hasta_kayıt == 1], v[v.hasta_kayıt > 1]
    # tek kayıt/hasta alt-örnekleme (1000 tekrar)
    rng = np.random.default_rng(7)
    grp_pos = [g.index.values for _, g in v.groupby("patient_id")]
    sub = []
    for _ in range(N_SUB):
        pick = np.array([p[rng.integers(len(p))] for p in grp_pos])
        d = v.loc[pick]
        gm = d.groupby("grup", observed=False).ae.mean()
        sub.append([d.ae.mean(), d.res.mean(), gm.mean()] + list(gm.values) + list(d.groupby("grup", observed=False).res.mean().values))
    sub = np.asarray(sub)
    t_sub = pd.DataFrame({
        "metrik": ["MAE", "bias", "makro_MAE"] + [f"MAE {g}" for g in GROUPS] + [f"bias {g}" for g in GROUPS],
        "tüm_kayıtlar": [v.ae.mean(), v.res.mean(), macro_mae] + list(t_err.MAE.values) + list(t_err.bias.values),
        "tek_kayıt/hasta_ort": sub.mean(0), "tek_kayıt/hasta_P2.5": np.percentile(sub, 2.5, 0),
        "tek_kayıt/hasta_P97.5": np.percentile(sub, 97.5, 0)}).round(3)
    t_sub["fark"] = (t_sub["tüm_kayıtlar"] - t_sub["tek_kayıt/hasta_ort"]).round(3)
    t_sub.to_csv(os.path.join(OUT, "a2_fold9_tek_kayit_alt_ornekleme.csv"), index=False)
    # hasta içi residual bağımlılığı (ICC(1), tek yönlü ANOVA; ≥2 kayıtlı hastalar)
    mm = multi.copy()
    k_i = mm.groupby("patient_id").size(); grand = mm.res.mean()
    ssb = (k_i * (mm.groupby("patient_id").res.mean() - grand) ** 2).sum()
    ssw = ((mm.res - mm.groupby("patient_id").res.transform("mean")) ** 2).sum()
    a_, N_ = len(k_i), len(mm)
    msb, msw = ssb / (a_ - 1), ssw / (N_ - a_)
    k0 = (N_ - (k_i ** 2).sum() / N_) / (a_ - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw)
    # en çok hata katkısı yapan hastalar
    contrib = v.groupby("patient_id").ae.sum().sort_values(ascending=False)
    top1 = contrib.head(int(np.ceil(0.01 * len(contrib)))).sum() / v.ae.sum()
    top5 = contrib.head(int(np.ceil(0.05 * len(contrib)))).sum() / v.ae.sum()
    infl = (v.ae.sum() - contrib) / (len(v) - n_rec.loc[contrib.index]) - v.ae.mean()   # hasta çıkarılınca MAE değişimi
    t_multi = pd.DataFrame([
        {"metrik": "kayıt sayısı", "tek_kayıtlı_hasta": len(single), "çok_kayıtlı_hasta": len(multi)},
        {"metrik": "hasta sayısı", "tek_kayıtlı_hasta": single.patient_id.nunique(), "çok_kayıtlı_hasta": multi.patient_id.nunique()},
        {"metrik": "MAE", "tek_kayıtlı_hasta": single.ae.mean(), "çok_kayıtlı_hasta": multi.ae.mean()},
        {"metrik": "bias", "tek_kayıtlı_hasta": single.res.mean(), "çok_kayıtlı_hasta": multi.res.mean()},
        {"metrik": "ort. yaş", "tek_kayıtlı_hasta": single.age.mean(), "çok_kayıtlı_hasta": multi.age.mean()},
        {"metrik": "toplam mutlak hatadaki pay %", "tek_kayıtlı_hasta": 100 * single.ae.sum() / v.ae.sum(),
         "çok_kayıtlı_hasta": 100 * multi.ae.sum() / v.ae.sum()},
    ]).round(3)
    t_multi.to_csv(os.path.join(OUT, "a2_fold9_tek_vs_cok_kayitli.csv"), index=False)
    mw = ss.mannwhitneyu(single.ae, multi.ae)

    # şekiller A2
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].hist(v.res, bins=np.arange(-45, 46, 2), color=C_TRAIN, edgecolor="white", lw=0.5)
    axs[0].axvline(0, color=INK2, lw=1); axs[0].axvline(v.res.mean(), color=C_VAL, lw=2, ls="--")
    axs[0].text(v.res.mean() + 1, axs[0].get_ylim()[1] * 0.92, f"bias {v.res.mean():+.2f}", fontsize=8, color=INK)
    style(axs[0], "Residual (tahmin − gerçek) dağılımı", "residual (yıl)", "kayıt")
    data = [v.res[v.grup == g].values for g in GROUPS]
    bp = axs[1].boxplot(data, tick_labels=GROUPS, showfliers=False, widths=0.55, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
    for p_ in bp["boxes"]:
        p_.set(facecolor="#b6d5f8", edgecolor=C_TRAIN)
    axs[1].plot(range(1, 8), t_err.bias.values, "o", color=C_VAL, ms=6, label="ortalama (bias)")
    axs[1].axhline(0, color=INK2, lw=1); axs[1].legend(frameon=False, fontsize=8)
    style(axs[1], "Yaş grubuna göre residual (kutu: IQR, bıyık 1.5·IQR)", "gerçek yaş grubu", "residual (yıl)")
    savefig(fig, "a2_residual_dagilimi.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    hb = axs[0].hexbin(v.age, v.pred, gridsize=35, cmap="Blues", mincnt=1, extent=(15, 92, 15, 92))
    axs[0].plot([15, 92], [15, 92], color=INK2, lw=1, ls="--", label="y = x")
    sl, ic = np.polyfit(v.age, v.pred, 1)
    axs[0].plot([18, 89], [ic + sl * 18, ic + sl * 89], color=C_VAL, lw=2, label=f"OLS: tahmin = {ic:.1f} + {sl:.3f}·yaş")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left"); fig.colorbar(hb, ax=axs[0], label="kayıt")
    style(axs[0], "Gerçek yaş – tahmin (fold 9)", "gerçek yaş", "tahmin yaşı")
    axs[1].scatter(v.age, v.res, s=8, color=C_TRAIN, alpha=0.25, lw=0)
    mids = [int(s.split(",")[0][1:]) + 2.5 for s in t_bin.index]
    axs[1].plot(mids, t_bin.ort_residual, "-o", color=C_VAL, lw=2, ms=6, label="5 yıllık ortalama residual")
    axs[1].plot([18, 89], [lr.intercept + lr.slope * 18, lr.intercept + lr.slope * 89], color=INK, lw=1, ls=":",
                label=f"OLS eğim {lr.slope:.3f}/yıl")
    axs[1].axhline(0, color=INK2, lw=1); axs[1].legend(frameon=False, fontsize=8)
    style(axs[1], "Yaş – residual ilişkisi", "gerçek yaş", "residual (yıl)")
    savefig(fig, "a2_gercek_tahmin_residual.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    axs[0].hist(pa.hasta_MAE, bins=np.arange(0, 46, 1.5), color=C_TRAIN, edgecolor="white", lw=0.5)
    axs[0].axvline(pat_weighted_mae, color=C_VAL, lw=2, ls="--")
    axs[0].text(pat_weighted_mae + 0.5, axs[0].get_ylim()[1] * 0.9, f"hasta-ağırlıklı MAE {pat_weighted_mae:.2f}", fontsize=8)
    style(axs[0], "Hasta bazlı ortalama mutlak hata", "hasta MAE (yıl)", "hasta")
    xg = np.arange(len(GROUPS))
    lo = t_sub.set_index("metrik").loc[[f"MAE {g}" for g in GROUPS]]
    axs[1].plot(xg, lo["tüm_kayıtlar"].values, "o", color=C_TRAIN, ms=7, label="tüm kayıtlar")
    axs[1].errorbar(xg + 0.15, lo["tek_kayıt/hasta_ort"].values,
                    yerr=[lo["tek_kayıt/hasta_ort"] - lo["tek_kayıt/hasta_P2.5"], lo["tek_kayıt/hasta_P97.5"] - lo["tek_kayıt/hasta_ort"]],
                    fmt="s", color=C_VAL, ms=6, capsize=3, label="1 kayıt/hasta (1000 tekrar, %95 aralık)")
    axs[1].set_xticks(xg, GROUPS); axs[1].legend(frameon=False, fontsize=8)
    style(axs[1], "Çoklu kaydın grup MAE'ye etkisi", "yaş grubu", "MAE (yıl)")
    savefig(fig, "a2_hasta_bazli_ve_coklu_kayit.png")

    # ================================================================ AŞAMA 3 — tasarım ön hesapları (YALNIZ TRAIN)
    assert set(tr.split) == {"train"} and set(tr.strat_fold) <= set(range(1, 9))
    n_g = tr.groupby("grup", observed=False).size().reindex(GROUPS)
    pi = n_g / n_g.sum()
    N = int(n_g.sum())
    design = []
    for name, alpha in (("E09/E10 birincil: tempere (α=0.5)", 0.5), ("duyarlılık seçeneği: tam denge (α=1)", 1.0)):
        q = pi ** (1 - alpha); q = q / q.sum()                 # hedef grup dağılımı
        w = q / pi                                             # kayıt ağırlığı (train kayıt ortalaması = 1)
        ess = (n_g * w).sum() ** 2 / (n_g * w ** 2).sum()
        for g in GROUPS:
            r = q[g] * N / n_g[g]                              # örneklemede beklenen tekrar/epoch
            design.append({"şema": name, "yaş_grubu": g, "train_kayıt": int(n_g[g]),
                           "train_hasta": tr[tr.grup == g].patient_id.nunique(), "π_train_%": 100 * pi[g],
                           "hedef_q_%": 100 * q[g], "E09_ağırlık_w": w[g], "E10_beklenen_tekrar/epoch": r,
                           "E10_epochta_görülen_benzersiz_%": 100 * (1 - np.exp(-r)),
                           "Kish_ESS": ess, "ESS/N": ess / N, "w_maks/w_min": w.max() / w.min()})
    t_design = pd.DataFrame(design).round(4)
    t_design.to_csv(os.path.join(OUT, "a3_agirlik_ornekleme_onhesap_TRAIN.csv"), index=False)
    # hasta çoklu-kaydı ile ağırlık etkileşimi (train)
    rpp_tr = tr.groupby("patient_id").size()
    tr["hasta_kayıt"] = tr.patient_id.map(rpp_tr)
    t_trmulti = tr.groupby("grup", observed=False).agg(kayıt=("ecg_id", "size"), hasta=("patient_id", "nunique"),
                                                       maks_kayıt_hasta=("hasta_kayıt", "max"),
                                                       çok_kayıtlı_pay_=("hasta_kayıt", lambda s: 100 * (s > 1).mean())).round(3)
    t_trmulti = t_trmulti.rename(columns={"çok_kayıtlı_pay_": "çok_kayıtlı_hastadan_kayıt_%"})
    t_trmulti.to_csv(os.path.join(OUT, "a3_train_coklu_kayit_grup.csv"))
    # tasarım gerekçesi için train OOF yanlılığı (fold 9 kullanılmadan)
    oof = pd.read_csv(OOF)
    assert set(oof.strat_fold) <= set(range(1, 9))
    chk("OOF tahminleri yalnız fold 1–8", set(oof.strat_fold) <= set(range(1, 9)), f"n={len(oof)}")
    oof["grup"] = age_group(oof.age); oof["res"] = oof.pred - oof.age
    t_oof = oof.groupby("grup", observed=False).agg(n=("res", "size"), MAE=("res", lambda r: r.abs().mean()),
                                                    bias=("res", "mean")).round(3)
    t_oof.to_csv(os.path.join(OUT, "a3_train_oof_yas_grubu.csv"))

    # E01 çok-seed referansı (mevcut fold 9 tahmin dosyaları; yeni çıkarım yok) → karşılaştırma eşiği için seed gürültüsü
    ref = []
    for rd in sorted(glob.glob(os.path.join(ROOT, "runs", "E01_primary", "seed*"))):
        p = pd.read_csv(os.path.join(rd, "val_predictions.csv"))
        assert set(p.ecg_id) == set(va.ecg_id)
        p["grup"] = age_group(p.age); p["res"] = p.pred - p.age
        gm = p.groupby("grup", observed=False).res
        row = {"run": os.path.basename(rd), "MAE": p.res.abs().mean(), "makro_MAE": gm.apply(lambda r: r.abs().mean()).mean(),
               "en_kötü_grup_MAE": gm.apply(lambda r: r.abs().mean()).max(), "bias_18-29": gm.mean()["18-29"],
               "bias_80-89": gm.mean()["80-89"], "residual~yaş_eğimi": ss.linregress(p.age, p.res).slope}
        row.update({f"MAE {g}": x for g, x in gm.apply(lambda r: r.abs().mean()).items()})
        ref.append(row)
    t_ref = pd.DataFrame(ref).set_index("run")
    t_ref.loc["ortalama"] = t_ref.mean(); t_ref.loc["std (ddof=1)"] = t_ref.iloc[:3].std(ddof=1)
    t_ref = t_ref.round(3)
    t_ref.to_csv(os.path.join(OUT, "a3_E01_cok_seed_referans_fold9.csv"))
    print("\n=== E01 REF\n", t_ref.T)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    xs = np.arange(len(GROUPS))
    for k, (name, col) in enumerate((("E09/E10 birincil: tempere (α=0.5)", C_TRAIN), ("duyarlılık seçeneği: tam denge (α=1)", C_VAL))):
        d = t_design[t_design.şema == name]
        ax.bar(xs + (k - 0.5) * 0.4, d["E09_ağırlık_w"], 0.38, color=col, label=name)
    ax.axhline(1, color=INK2, lw=1, ls="--"); ax.set_xticks(xs, GROUPS); ax.legend(frameon=False, fontsize=8)
    style(ax, "Train'den hesaplanan grup ağırlığı w_g = q_g / π_g", "yaş grubu", "ağırlık (train ort. = 1)")
    savefig(fig, "a3_grup_agirliklari_train.png")

    # ================================================================ bütünlük (sonra)
    snap_after = snapshot()
    same = snap_before.merge(snap_after, on=["dosya", "yöntem"], suffixes=("_önce", "_sonra"), how="outer")
    same["değişmedi"] = same["değer_önce"] == same["değer_sonra"]
    same.to_csv(os.path.join(OUT, "b_korunan_dosyalar_hash.csv"), index=False)
    chk("Korunan dosyalar değişmedi (önce/sonra)", same["değişmedi"].all(), f"{len(same)} dosya")
    written = [os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(OUT, "**", "*"), recursive=True) if os.path.isfile(p)]
    chk("Çıktılar yalnız reports/age_bias_analysis/ altında", all(w.startswith(os.path.join("reports", "age_bias_analysis")) for w in written))
    t_chk = pd.DataFrame(checks)
    t_chk.to_csv(os.path.join(OUT, "b_butunluk_kontrolleri.csv"), index=False)

    summary = dict(
        created=t0.isoformat(timespec="seconds"), run=os.path.relpath(RUN, ROOT), n_train=len(tr), n_val=len(va),
        p_train=int(tr.patient_id.nunique()), p_val=int(va.patient_id.nunique()), overall={k: float(x) for k, x in overall.items()},
        macro_mae=float(macro_mae), worst=str(worst), worst_mae=float(t_err.MAE.max()),
        res_age_slope=float(lr.slope), res_age_slope_ci=[float(lr.slope - 1.96 * lr.stderr), float(lr.slope + 1.96 * lr.stderr)],
        res_age_spearman=float(sp.statistic), cond_on_pred_slope=float(lr_pred.slope),
        pat_weighted_mae=float(pat_weighted_mae), icc=float(icc), top1=float(top1), top5=float(top5),
        max_infl=float(infl.abs().max()), mw_p=float(mw.pvalue),
        multi_group_pat={k: int(x) for k, x in multi_group_pat.items()},
        rpp_all={s: {int(c): int(n) for c, n in r.items()} for s, r in t_rpp_all.iterrows()},
        chi_p=float(chi_p), ks_p=float(ks.pvalue), ks_d=float(ks.statistic), wd=float(wd),
        all_checks_pass=bool((t_chk["sonuç"] == "GEÇTİ").all()))
    json.dump(summary, open(os.path.join(OUT, "ozet.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # konsola rapor için tablolar
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    for name, t in [("GRUP", t_groups), ("DESC", t_desc), ("DIFF", t_diff), ("TESTS", dist_tests), ("RPP", t_rpp_all),
                    ("ERR", t_err), ("BIN", t_bin), ("PREDBIN", t_predbin), ("SUB", t_sub), ("MULTI", t_multi),
                    ("DESIGN", t_design), ("TRMULTI", t_trmulti), ("OOF", t_oof), ("CHK", t_chk)]:
        print(f"\n=== {name}\n{t}")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
