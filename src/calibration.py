"""
calibration.py
==============
OOF tabanlı yaş-tahmini kalibrasyonu (yalnızca araştırma amaçlı).

* Katsayılar YALNIZCA OOF tahminlerinden (train fold 1–8) öğrenilir; `fit_*` fonksiyonları train dışı satırı reddeder.
* Birincil yöntem: doğrusal  Age = a + b × predicted_age  (OLS).
* Keşifsel: izotonik regresyon (monoton, doğrusal olmayan) — birincil yöntem DEĞİLDİR.
* Katsayılar dondurulur ve fold 9 (validation) tahminlerine yalnızca UYGULANIR; fold 9'da öğrenme/seçim yapılmaz.
* Yaş grubu başına ayrı katsayı yoktur. Test fold 10 yüklenmez.

    python src/calibration.py --oof-dir runs/OOF_E01/<zaman>
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

ROOT = D.PROJECT_ROOT
OUT = os.path.join(ROOT, "reports", "calibration", "oof")
BINS = [18, 30, 40, 50, 60, 70, 80, 90]
GROUPS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
N_BOOT = 2000


# ----------------------------------------------------------------------------- kalibrasyon modelleri
def _require_train_only(ecg_ids, meta: pd.DataFrame):
    sp = set(meta.loc[np.asarray(ecg_ids, dtype=np.int64), "split"])
    if sp != {"train"}:
        raise ValueError(f"Kalibrasyon katsayıları yalnızca OOF (train fold 1–8) verisinden öğrenilebilir; bulunan: {sp}")


def fit_linear(pred, age, ecg_ids, meta) -> dict:
    _require_train_only(ecg_ids, meta)
    b, a = np.polyfit(np.asarray(pred, float), np.asarray(age, float), 1)
    return {"method": "linear", "formula": "Age = a + b * predicted_age", "a": float(a), "b": float(b), "n": int(len(pred))}


def apply_linear(pred, c: dict):
    return c["a"] + c["b"] * np.asarray(pred, float)


def fit_isotonic(pred, age, ecg_ids, meta) -> dict:
    from sklearn.isotonic import IsotonicRegression
    _require_train_only(ecg_ids, meta)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(np.asarray(pred, float), np.asarray(age, float))
    return {"method": "isotonic (keşifsel)", "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist(), "n": int(len(pred))}


def apply_isotonic(pred, c: dict):
    return np.interp(np.asarray(pred, float), c["x"], c["y"])        # eşikler arası doğrusal, dışarıda kırpma


# ----------------------------------------------------------------------------- metrikler
def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float); e = p - y
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())), "r": float(np.corrcoef(y, p)[0, 1]),
            "bias": float(e.mean()), "eğim(tahmin~yaş)": float(np.polyfit(y, p, 1)[0])}


def by_group(y, p) -> pd.DataFrame:
    e = np.asarray(p, float) - np.asarray(y, float)
    g = pd.cut(np.asarray(y, float), BINS, labels=GROUPS, right=False)
    return pd.DataFrame({"g": g, "e": e}).groupby("g", observed=False).e.agg(n="size", MAE=lambda x: np.abs(x).mean(), bias="mean")


def patient_bootstrap(stat_fn, pid, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); up = np.unique(pid); pos = {q: np.where(pid == q)[0] for q in up}
    out = np.empty(n)
    for k in range(n):
        out[k] = stat_fn(np.concatenate([pos[q] for q in rng.choice(up, len(up), replace=True)]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- OOF güvenlik doğrulaması
def verify_oof(oof_dir: str, store: D.ECGStore) -> tuple[pd.DataFrame, dict]:
    M = store.meta; pid = M.patient_id.values
    plan = json.load(open(os.path.join(oof_dir, "oof_plan.json"), encoding="utf-8"))
    excl = {int(e) for e in plan["config"]["data"]["excluded_ecg_ids"]}
    frames, checks, ids = [], {}, []
    for k in plan["folds"]:
        fd = os.path.join(oof_dir, f"fold{k}")
        tr, mo, he = (np.load(os.path.join(fd, f"{n}_idx.npy")) for n in ("train", "monitor", "heldout"))
        df = pd.read_csv(os.path.join(fd, "oof_predictions.csv"))
        s = json.load(open(os.path.join(fd, "summary.json")))
        allidx = np.r_[tr, mo, he]
        checks[k] = {
            "kayıt_çakışması_yok": not (set(he) & set(tr) or set(he) & set(mo) or set(tr) & set(mo)),
            "hasta_çakışması_yok": not (set(pid[he]) & set(pid[tr]) or set(pid[he]) & set(pid[mo]) or set(pid[tr]) & set(pid[mo])),
            "yalnız_train_split": set(M.split.values[allidx]) == {"train"},
            "fold9_10_yok": not ({9, 10} & set(M.strat_fold.values[allidx])),
            "tahmin_kümesi_yalnız_fold_k": set(M.strat_fold.values[he]) == {k},
            "eğitimde_fold_k_yok": k not in set(M.strat_fold.values[np.r_[tr, mo]]),
            "12591_yok": not (excl & set(M.index.values[allidx])),
            "kesin_pacing_yok": not (M.pacing_class.values[allidx] == "definite").any(),
            "tahmin_dosyası=heldout": sorted(df.ecg_id) == sorted(M.index.values[he].tolist()),
            "checkpoint_kaydedilmedi": not glob.glob(os.path.join(fd, "*.pt")),
        }
        ids.append(s["model_weights_sha256"])
        frames.append(df)
    oof = pd.concat(frames, ignore_index=True)
    scope = D.scope_v2(M, plan["config"]["data"]["pacing_policy"], None, exclude_ids=list(excl))
    glob_checks = {
        "her_kayıt_tam_bir_kez": oof.ecg_id.is_unique and set(oof.ecg_id) == set(M.index[scope.use_train]),
        "model_kimlikleri_benzersiz": len(set(ids)) == len(ids),
    }
    chk = pd.DataFrame(checks).T
    if not (chk.all().all() and all(glob_checks.values())):
        raise RuntimeError(f"OOF güvenlik doğrulaması BAŞARISIZ:\n{chk}\n{glob_checks}")
    return oof, {"per_fold": chk, "global": glob_checks, "model_ids": ids, "plan": plan}


# ----------------------------------------------------------------------------- ana analiz
def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ap = argparse.ArgumentParser(); ap.add_argument("--oof-dir", required=True)
    a = ap.parse_args(argv)
    oof_dir = os.path.abspath(a.oof_dir); os.makedirs(OUT, exist_ok=True)
    store = D.ECGStore(); M = store.meta
    oof, ver = verify_oof(oof_dir, store)
    oof.to_csv(os.path.join(OUT, "oof_tahminleri.csv"), index=False)
    oof_sha = sha256_file(os.path.join(OUT, "oof_tahminleri.csv"))

    # ---- katsayılar (yalnız OOF)
    lin = fit_linear(oof.pred, oof.age, oof.ecg_id, M)
    iso = fit_isotonic(oof.pred, oof.age, oof.ecg_id, M)
    opid = oof.patient_id.values
    ci_a = patient_bootstrap(lambda ix: np.polyfit(oof.pred.values[ix], oof.age.values[ix], 1)[1], opid, seed=1)
    ci_b = patient_bootstrap(lambda ix: np.polyfit(oof.pred.values[ix], oof.age.values[ix], 1)[0], opid, seed=2)
    lin.update({"a_%95GA": ci_a, "b_%95GA": ci_b})
    # Katsayı kararlılığı: OOF turları arasında çapraz uyum (7 turda öğren, 8.'ye uygula)
    cf_rows, oof_cf = [], np.empty(len(oof))
    for k in sorted(oof.oof_round.unique()):
        m_ = oof.oof_round.values == k
        c = fit_linear(oof.pred[~m_], oof.age[~m_], oof.ecg_id[~m_], M)
        oof_cf[m_] = apply_linear(oof.pred[m_], c)
        cf_rows.append({"bırakılan_tur": k, "a": c["a"], "b": c["b"]})
    coef = {"created_at": _dt.datetime.now().isoformat(timespec="seconds"), "source": os.path.relpath(oof_dir, ROOT),
            "oof_predictions_sha256": oof_sha, "n_oof": int(len(oof)), "linear_primary": lin, "isotonic_exploratory": iso,
            "model_ids": ver["model_ids"], "uyarı": "Yalnızca araştırma amaçlı; klinik geçerlilik kanıtı değildir."}
    json.dump(coef, open(os.path.join(OUT, "kalibrasyon_katsayilari.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    # ---- OOF tur özetleri
    fold_rows = []
    for k in ver["plan"]["folds"]:
        s = json.load(open(os.path.join(oof_dir, f"fold{k}", "summary.json")))
        fold_rows.append({kk: s[kk] for kk in ("oof_round", "n_train", "n_monitor", "n_heldout", "best_epoch", "epochs_run",
                                                "early_stopped", "monitor_mae_best", "train_mae_eval", "heldout_mae",
                                                "heldout_r", "heldout_slope", "heldout_bias", "val_inference_mae", "duration_min")}
                         | {"model_id": s["model_weights_sha256"][:16]})
    folds = pd.DataFrame(fold_rows).set_index("oof_round")
    folds.round(4).to_csv(os.path.join(OUT, "oof_tur_ozetleri.csv"))
    oof_tab = pd.DataFrame({
        "ham": metrics(oof.age, oof.pred),
        "doğrusal (OOF'ta öğren/uygula — in-sample)": metrics(oof.age, apply_linear(oof.pred, lin)),
        "doğrusal (OOF turları arası çapraz uyum)": metrics(oof.age, oof_cf),
        "izotonik (OOF in-sample, keşifsel)": metrics(oof.age, apply_isotonic(oof.pred, iso)),
    }).T

    # ---- fold 9: katsayılar DONDURULMUŞ, yalnız uygulama
    def load_val(seed):
        f = glob.glob(os.path.join(ROOT, "runs", "E01_primary", f"seed{seed}_*", "val_predictions.csv"))
        assert len(f) == 1
        v = pd.read_csv(f[0]).set_index("ecg_id").sort_index()
        assert set(M.loc[v.index, "split"]) == {"val"}
        return v
    vals = {s: load_val(s) for s in (42, 123, 2026)}
    idx = vals[42].index
    assert all(v.index.equals(idx) for v in vals.values())
    y = vals[42].age.values.astype(float); vpid = M.loc[idx, "patient_id"].values
    # İkincil: 8 OOF modelinin fold 9 çıkarımlarının ortalaması (OOF dağılımıyla tutarlı model ailesi)
    oofv = pd.concat([pd.read_csv(os.path.join(oof_dir, f"fold{k}", "val_inference.csv")) for k in ver["plan"]["folds"]])
    oofv_mean = oofv.groupby("ecg_id").pred.mean().loc[idx].values
    sources = {"E01 seed 42 (birincil)": vals[42].pred.values, "E01 seed 123": vals[123].pred.values,
               "E01 seed 2026": vals[2026].pred.values, "8 OOF modeli ortalaması (ikincil)": oofv_mean}
    rows, grp_mae, grp_bias, deltas = [], {}, {}, []
    for name, p in sources.items():
        for meth, q in [("ham", p), ("doğrusal (birincil)", apply_linear(p, lin)), ("izotonik (keşifsel)", apply_isotonic(p, iso))]:
            rows.append({"kaynak": name, "yöntem": meth, **metrics(y, q)})
            if name.startswith("E01 seed 42"):
                g = by_group(y, q); grp_mae[meth] = g.MAE; grp_bias[meth] = g.bias; grp_n = g.n
        for meth, fn in [("doğrusal", lambda p: apply_linear(p, lin)), ("izotonik", lambda p: apply_isotonic(p, iso))]:
            q = fn(p); d = np.abs(q - y) - np.abs(p - y)
            lo, hi = patient_bootstrap(lambda ix: d[ix].mean(), vpid, seed=3)
            deltas.append({"kaynak": name, "yöntem": meth, "ΔMAE (düzeltilmiş − ham)": float(d.mean()), "%95 GA alt": lo, "%95 GA üst": hi})
    val_tab = pd.DataFrame(rows).set_index(["kaynak", "yöntem"])
    e01 = val_tab.loc[[k for k in sources if k.startswith("E01")]].groupby(level="yöntem", sort=False).agg(["mean", "std"])
    dtab = pd.DataFrame(deltas).set_index(["kaynak", "yöntem"])
    gm = pd.DataFrame(grp_mae).assign(n=grp_n); gb = pd.DataFrame(grp_bias).assign(n=grp_n)
    for df_, n_ in [(val_tab, "val_ham_duzeltilmis.csv"), (dtab, "val_delta_mae.csv"), (gm, "val_yas_grubu_mae.csv"),
                    (gb, "val_yas_grubu_bias.csv"), (oof_tab, "oof_kalibrasyon_metrikleri.csv"), (pd.DataFrame(cf_rows), "oof_capraz_katsayilar.csv")]:
        df_.round(4).to_csv(os.path.join(OUT, n_))
    pd.DataFrame(ver["per_fold"]).to_csv(os.path.join(OUT, "oof_guvenlik_kontrolleri.csv"))

    # ---- şekiller (dataviz: slot renkleri, tek eksen, doğrudan etiket)
    C1, C2, C3, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"

    def style(ax):
        ax.spines[["top", "right"]].set_visible(False)
        for s_ in ("left", "bottom"):
            ax.spines[s_].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

    def binned(x, yv, lo=18, hi=95, w=5):
        e_ = np.arange(lo, hi, w); mid = (e_[:-1] + e_[1:]) / 2
        return mid, np.array([yv[(x >= l) & (x < h)].mean() if ((x >= l) & (x < h)).sum() >= 10 else np.nan for l, h in zip(e_[:-1], e_[1:])])

    # 1) OOF: tahmin → yaş ilişkisi ve öğrenilen eşlemeler
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.scatter(oof.pred, oof.age, s=4, color="#b6d5f8", edgecolors="none", label=f"OOF kayıtları (n={len(oof)})")
    xs = np.linspace(oof.pred.min(), oof.pred.max(), 200)
    ax.plot(xs, apply_linear(xs, lin), color=C2, lw=2, label=f"doğrusal: Age = {lin['a']:.2f} + {lin['b']:.3f}·p")
    ax.plot(xs, apply_isotonic(xs, iso), color=C3, lw=2, ls="--", label="izotonik (keşifsel)")
    ax.plot([15, 95], [15, 95], color=INK2, lw=1, ls=":", label="y = x")
    ax.set_xlim(15, 95); ax.set_ylim(15, 95); ax.set_aspect("equal")
    ax.set_xlabel("OOF tahmini (yıl)", color=INK); ax.set_ylabel("Kronolojik yaş (yıl)", color=INK)
    ax.set_title("Kalibrasyon eşlemeleri (yalnız OOF'tan öğrenildi)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left"); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "oof_kalibrasyon_eslemeleri.png"), dpi=150); plt.close(fig)

    # 2) Val (E01 seed 42): yaş bini ortalaması — ham vs düzeltilmiş
    p42 = sources["E01 seed 42 (birincil)"]
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    for q, c, mk, lab in [(p42, C1, "o", "ham"), (apply_linear(p42, lin), C2, "s", "doğrusal (birincil)"),
                          (apply_isotonic(p42, iso), C3, "^", "izotonik (keşifsel)")]:
        mid, bm = binned(y, q); ax.plot(mid, bm, color=c, marker=mk, lw=2, ms=6, markeredgecolor="white", label=lab)
    ax.plot([15, 95], [15, 95], color=INK2, lw=1, ls=":", label="ideal (y = x)")
    ax.set_xlim(15, 95); ax.set_ylim(15, 95); ax.set_aspect("equal")
    ax.set_xlabel("Kronolojik yaş (yıl)", color=INK); ax.set_ylabel("Ortalama tahmin, 5 yıllık bin (yıl)", color=INK)
    ax.set_title("Fold 9 · E01 seed 42 · dondurulmuş OOF katsayıları", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); style(ax)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "val_kalibrasyon_egrisi.png"), dpi=150); plt.close(fig)

    # 3) Val yaş grubu MAE ve bias (iki panel, tek eksen kuralı)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); xg = np.arange(len(GROUPS))
    for meth, c, mk in [("ham", C1, "o"), ("doğrusal (birincil)", C2, "s"), ("izotonik (keşifsel)", C3, "^")]:
        axs[0].plot(xg, gm[meth].values, color=c, marker=mk, lw=2, ms=6, markeredgecolor="white", label=meth)
        axs[1].plot(xg, gb[meth].values, color=c, marker=mk, lw=2, ms=6, markeredgecolor="white", label=meth)
    axs[1].axhline(0, color=INK2, lw=1)
    for ax, t_, yl in [(axs[0], "Fold 9 MAE · yaş grubu (E01 seed 42)", "MAE (yıl)"),
                       (axs[1], "Fold 9 ortalama sapma · yaş grubu", "Sapma (yıl)")]:
        ax.set_xticks(xg); ax.set_xticklabels(GROUPS); ax.set_xlabel("Yaş grubu", color=INK); ax.set_ylabel(yl, color=INK)
        ax.set_title(t_, color=INK, fontsize=10, loc="left"); style(ax)
    axs[0].legend(frameon=False, fontsize=8, loc="upper center")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "val_yas_grubu_mae_bias.png"), dpi=150); plt.close(fig)

    # ---- rapor
    T = lambda df: df.to_markdown()
    vch = ver["per_fold"]
    rep = f"""# OOF Tabanlı Kalibrasyon — Sonuç Raporu (yalnızca araştırma amaçlı)

- Oluşturulma: {coef['created_at']} · Kod: `src/oof.py`, `src/calibration.py`
- OOF kaynağı: `{coef['source']}` · OOF tahmin dosyası SHA-256: `{oof_sha[:16]}…`

> **Uyarılar.** (1) Katsayılar yalnızca OOF tahminlerinden (train fold 1–8) öğrenilmiştir; fold 9'da hiçbir katsayı öğrenilmemiş,
> hiçbir seçim/optimizasyon yapılmamıştır. (2) Fold 9 sonuçları **bağımsız test performansı değildir**: fold 9 daha önce E01'in erken
> durdurmasında ve deney karşılaştırmalarında kullanılmıştır. (3) OOF kalibrasyonu modelin **nihai klinik geçerliliğini kanıtlamaz.**
> (4) Test fold 10 hiçbir aşamada yüklenmemiştir. (5) Yaş grubu başına ayrı katsayı oluşturulmamış, yaş dengeli örnekleme uygulanmamıştır.

## 1. OOF tasarımı
- Kapsam: E01 birincil train kapsamı, {coef['n_oof']} kayıt (kesin pacing ve 12591 hariç), fold 1–8.
- Tur k: tahmin = fold k; eğitim yalnızca kalan 7 fold'dan. Erken durdurma (E01 ile aynı kural: sabır 10, en fazla 60 epoch,
  ReduceLROnPlateau) fold 9 yerine 7 fold'un hastalarından seçilen **1/8'lik hasta-düzeyi iç izleme kümesiyle** yapılır.
- Seed politikası: model tohumu 42 (tüm turlar); iç ayrım tohumu 1000 + k. Normalizasyon her turun kendi eğitim satırlarından.
- Checkpoint saklanmadı; model kimliği = en iyi ağırlıkların SHA-256 özeti.

## 2. OOF güvenlik doğrulaması (dosyalar üzerinden bağımsız)
{T(vch)}

Genel: {ver['global']}

## 3. OOF tur sonuçları
{T(folds.round(3))}

## 4. Kalibrasyon katsayıları (yalnız OOF)
- **Birincil — doğrusal:** Age = **{lin['a']:.3f}** + **{lin['b']:.4f}** × predicted_age
  (hasta-bootstrap %95 GA: a {ci_a[0]:.2f}…{ci_a[1]:.2f}; b {ci_b[0]:.4f}…{ci_b[1]:.4f}; n = {lin['n']})
- Katsayı kararlılığı (bir OOF turu dışarıda öğrenilen a, b): a {pd.DataFrame(cf_rows).a.min():.2f}…{pd.DataFrame(cf_rows).a.max():.2f},
  b {pd.DataFrame(cf_rows).b.min():.4f}…{pd.DataFrame(cf_rows).b.max():.4f}
- Keşifsel — izotonik: {len(iso['x'])} eşik noktası (`kalibrasyon_katsayilari.json`).

OOF üzerinde (in-sample satırlar iyimserdir):
{T(oof_tab.round(3))}

## 5. Fold 9 — ham ve düzeltilmiş (katsayılar dondurulmuş)
{T(val_tab.round(3))}

E01 üç seed özeti (ortalama, std):
{T(e01.round(3))}

Eşleştirilmiş fark (düzeltilmiş − ham MAE; hasta-bootstrap %95 GA):
{T(dtab.round(3))}

## 6. Yaş gruplarına göre (fold 9, E01 seed 42)
MAE:
{T(gm.round(2))}

Ortalama sapma (tahmin − gerçek):
{T(gb.round(2))}

## 7. Şekiller ve dosyalar
- `oof_kalibrasyon_eslemeleri.png`, `val_kalibrasyon_egrisi.png`, `val_yas_grubu_mae_bias.png`
- `oof_tahminleri.csv`, `kalibrasyon_katsayilari.json`, `oof_tur_ozetleri.csv`, `oof_guvenlik_kontrolleri.csv`,
  `oof_kalibrasyon_metrikleri.csv`, `oof_capraz_katsayilar.csv`, `val_ham_duzeltilmis.csv`, `val_delta_mae.csv`,
  `val_yas_grubu_mae.csv`, `val_yas_grubu_bias.csv`
"""
    open(os.path.join(OUT, "oof_kalibrasyon_raporu.md"), "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
