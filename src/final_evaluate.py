"""
final_evaluate.py
=================
Nihai test (fold 10) değerlendiricisi — kontrollü, TEK SEFERLİK.
Protokol: reports/final_evaluation_protocol/ (final_test_protocol.md, evaluation_metrics_specification.md, test_access_plan.md)

Modlar
------
    python src/final_evaluate.py --create-lock --carry-metadata-hash-from <eski_kilit.json>   # kilitler; metadata baytları okunmaz
    python src/final_evaluate.py --verify-lock [--skip-metadata-hash]   # kilidi doğrular (seçenekle metadata baytları okunmaz)
    python src/final_evaluate.py --rehearsal-fold9             # TÜM hattı fold 9 (val) üzerinde prova eder (test sinyali okunmaz)
    python src/final_evaluate.py --confirm-test-access --approval-note "<kullanıcı onayı, tarih>"   # NİHAİ TEST — yalnız onayla, ÖN PLANDA

Güvenceler
----------
* Metadata CSV'si 2000 satırlık parçalar hâlinde ayrıştırılır; istenmeyen split satırları (prova modunda fold 10) her parça
  ayrıştırıldıktan sonra filtrelenip atılır. Bu satırlar GEÇİCİ olarak ayrıştırılır, hiçbir hesaplamada kullanılmaz ve saklanmaz.
* Sinyal yalnız SafeStore.get ile, yalnız izin verilen satırlardan okunur; başka satır istenirse RuntimeError. Kaynak/satır
  doğrulaması sinyal okumadan ÖNCE, tamlık ve sonluluk kontrolü okumadan SONRA yapılır; eksik/geçersiz satırda tahmin üretilmez.
* Her model kendi run klasöründeki train-tabanlı norm_stats.json ile normalize edilir; test istatistiği hesaplanmaz.
* Test üzerinde hiçbir öğrenme/kalibrasyon/seçim yapılmaz; tüm metrikler önceden sabitlenmiş tek bir fonksiyonla hesaplanır.
* Test modu: kilit (SHA-256) birebir doğrulanmadan, `--confirm-test-access` ve onay notu verilmeden, ya da daha önce tamamlanmış
  bir test değerlendirmesi varken çalışmaz. Her erişim ACCESS_LOG.jsonl'e (ekle-yalnız) yazılır.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

ROOT = D.PROJECT_ROOT
PROTO = os.path.join(ROOT, "reports", "final_evaluation_protocol")
LOCK = os.path.join(PROTO, "model_selection_lock.json")
FINAL_OUT = os.path.join(ROOT, "reports", "final_evaluation")
REHEARSAL_OUT = os.path.join(PROTO, "rehearsal_fold9")
META_V2 = os.path.join(ROOT, "data", "processed", "v2", "metadata_v2.csv")

BINS = [18, 30, 40, 50, 60, 70, 80, 90]
GROUPS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
SEEDS = [42, 123, 2026]
EXPERIMENTS = {"E01": "E01_primary", "E09": "E09_age_weighted_loss", "E10": "E10_age_balanced_sampling"}
# Önceden seçilmiş run klasörleri (fold 9 analizlerinde kullanılanlar). E10 s2026'nın bit-düzeyinde özdeş tekrarı kilitte not edilir.
CANDIDATES = {
    ("E01", 42): "runs/E01_primary/seed42_20261130_180543",
    ("E01", 123): "runs/E01_primary/seed123_20261130_182507",
    ("E01", 2026): "runs/E01_primary/seed2026_20261130_184117",
    ("E09", 42): "runs/E09_age_weighted_loss/seed42_20261201_165116",
    ("E09", 123): "runs/E09_age_weighted_loss/seed123_20261201_171304",
    ("E09", 2026): "runs/E09_age_weighted_loss/seed2026_20261201_172954",
    ("E10", 42): "runs/E10_age_balanced_sampling/seed42_20261201_175036",
    ("E10", 123): "runs/E10_age_balanced_sampling/seed123_20261201_181131",
    ("E10", 2026): "runs/E10_age_balanced_sampling/seed2026_20261201_183838",
}
RUN_FILES = ("best.pt", "config.json", "norm_stats.json", "train_idx.npy", "val_idx.npy", "summary.json", "val_predictions.csv")
PROTOCOL_FILES = ("final_test_protocol.md", "model_selection_lock.md", "evaluation_metrics_specification.md",
                  "test_access_plan.md", "aday_modeller.csv")
REHEARSAL_FILES = ("metrikler_model_bazli.csv", "metrikler_deney_3seed.csv", "karsilastirmalar.csv",
                   "karar_olcutleri_betimsel.csv", "alt_grup_metrikleri.csv", "populasyon.json", "yeniden_uretim.csv",
                   "prova_bilgisi.json")
META_KEY = "data/processed/v2/metadata_v2.csv"
# PTB-XL kodlaması (ptbxl_database.csv: sex 0 = erkek, 1 = kadın); önceki raporlarla (analyze_run.py) aynı.
SUBGROUP_LABELS = {"sex": {"0": "erkek (0)", "1": "kadın (1)", "0.0": "erkek (0)", "1.0": "kadın (1)"},
                   "norm_100": {"True": "NORM=100 (yalnız normal EKG etiketi)", "False": "NORM=100 değil"},
                   "pacing_class": {"none": "pacing yok", "possible": "olası pacing", "definite": "kesin pacing"}}
N_BOOT = 2000
BOOT_SEED = 20261201
THR_MACRO, THR_OVERALL = -0.40, 0.20


# ============================================================================ yardımcılar
def sha256(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return _dt.datetime.now().isoformat(timespec="seconds")


def group_codes(age):
    """0..6 = 18-29 … 80-89; −1 = aralık dışı (genel metriklere girer, grup metriklerine girmez)."""
    a = np.asarray(age, dtype=np.float64)
    g = np.searchsorted(np.asarray(BINS, dtype=np.float64), a, side="right") - 1
    g[(a < BINS[0]) | (a >= BINS[-1]) | ~np.isfinite(a)] = -1
    return g


def load_meta(allowed_splits: set[str]) -> pd.DataFrame:
    """metadata_v2'yi 2000 satırlık parçalar hâlinde ayrıştırır; her parçadaki izin verilmeyen split satırları ayrıştırıldıktan
    hemen sonra filtrelenir. Bu satırlar geçici olarak ayrıştırılır, döndürülmez, saklanmaz ve hiçbir hesaplamada kullanılmaz."""
    cols = ["ecg_id", "idx", "patient_id", "age", "sex", "strat_fold", "split", "pacing_class", "norm_100", "source", "src_row"]
    parts = [c[c.split.isin(allowed_splits)] for c in pd.read_csv(META_V2, usecols=cols, chunksize=2000)]
    m = pd.concat(parts, ignore_index=True)
    assert set(m.split) <= allowed_splits
    if "test" not in allowed_splits:
        assert (m.strat_fold != 10).all()
    return m


SOURCES = ("main", "supplement")
X_PATHS = {"main": os.path.join(ROOT, "data", "processed", "X_filtered_mv.npy"),
           "supplement": os.path.join(ROOT, "data", "processed", "v2", "X_supplement_mv.npy")}


class SafeStoreError(RuntimeError):
    pass


class SafeStore:
    """Yalnız izin verilen satırların sinyalini okuyan salt-okunur erişim (ECGStore ile aynı adresleme).

    Sinyal OKUMADAN ÖNCE (kurucuda): gerekli sütunlar, idx benzersizliği, source ∈ {main, supplement}, src_row tamsayı/sonlu/
    aralık içi ve (source, src_row) çiftlerinin benzersizliği doğrulanır; dizilerin yalnız başlığı (şekil) okunur.
    Sinyal OKUDUKTAN SONRA (get): her satırın doldurulduğu, değerlerin sonlu olduğu ve hiçbir satırın tamamen sıfır olmadığı doğrulanır.
    Herhangi bir ihlalde SafeStoreError → tahmin üretilmez."""

    def __init__(self, meta: pd.DataFrame, x_paths: dict | None = None):
        need = {"idx", "source", "src_row"}
        if not need <= set(meta.columns):
            raise SafeStoreError(f"SafeStore: eksik metadata sütunu {need - set(meta.columns)}")
        if meta.idx.isna().any() or meta.idx.duplicated().any():
            raise SafeStoreError("SafeStore: idx boş veya tekrarlı")
        bad_src = sorted(set(meta.source.astype(str)) - set(SOURCES))
        if meta.source.isna().any() or bad_src:
            raise SafeStoreError(f"SafeStore: bilinmeyen/boş source değeri {bad_src}")
        sr = pd.to_numeric(meta.src_row, errors="coerce")
        if sr.isna().any() or not np.all(np.isfinite(sr)) or not np.all(sr == np.floor(sr)) or (sr < 0).any():
            raise SafeStoreError("SafeStore: src_row boş, tamsayı olmayan veya negatif")
        paths = x_paths or X_PATHS
        self.X = {s: np.load(paths[s], mmap_mode="r") for s in SOURCES}       # memmap: yalnız başlık okunur
        for s, X in self.X.items():
            if X.ndim != 3 or X.shape[1] != 1000 or X.shape[2] != 12:
                raise SafeStoreError(f"SafeStore: {s} dizisinin şekli beklenmedik {X.shape}")
            n_s = int(X.shape[0]); r = sr[meta.source.values == s]
            if (r >= n_s).any():
                raise SafeStoreError(f"SafeStore: {s} için src_row aralık dışı (dizi satırı {n_s})")
        if pd.DataFrame({"s": meta.source.values, "r": sr.values}).duplicated().any():
            raise SafeStoreError("SafeStore: aynı (source, src_row) birden fazla idx'e eşlenmiş")
        self.meta = meta.assign(src_row=sr.astype(np.int64).values).set_index("idx", drop=False)
        self.allowed = set(self.meta.idx.astype(np.int64).tolist())
        self.rows_read: set[int] = set()

    def get(self, idx, window):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.ndim != 1 or len(idx) == 0:
            raise SafeStoreError("SafeStore: boş veya geçersiz indeks isteği")
        if not set(idx.tolist()) <= self.allowed:
            raise SafeStoreError("SafeStore: izin verilmeyen satır istendi — durduruldu (sinyal okunmadı)")
        w = D.WINDOWS[window]
        out = np.full((len(idx), w.stop - w.start, 12), np.nan, np.float32)
        filled = np.zeros(len(idx), bool)
        src = self.meta.loc[idx, "source"].values; row = self.meta.loc[idx, "src_row"].values.astype(np.int64)
        for name in SOURCES:
            pos = np.where(src == name)[0]
            if len(pos):
                o = np.argsort(row[pos]); out[pos[o]] = self.X[name][row[pos][o], w, :]
                filled[pos] = True
        if not filled.all():
            raise SafeStoreError(f"SafeStore: {int((~filled).sum())} satır doldurulmadı — tahmin üretilmeyecek")
        if not np.isfinite(out).all():
            raise SafeStoreError("SafeStore: sonlu olmayan (NaN/inf) sinyal değeri — tahmin üretilmeyecek")
        if (np.abs(out).reshape(len(idx), -1).max(1) == 0).any():
            raise SafeStoreError("SafeStore: tamamen sıfır (boş) sinyal satırı — tahmin üretilmeyecek")
        self.rows_read.update(idx.tolist())
        return out


def predict(run_dir, store: SafeStore, idx):
    import torch
    from models import build_model
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
    stats = json.load(open(os.path.join(run_dir, "norm_stats.json")))          # train-tabanlı, run'dan
    d, bs = cfg["data"], cfg["training"]["batch_size"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(dev)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=dev, weights_only=True))
    model.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(idx), bs):
            x = D.normalize(store.get(idx[k:k + bs], d["window"]), d["normalization"], stats)
            out.append(model(torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1))).to(dev)).float().cpu().numpy())
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    p = np.concatenate(out)
    if p.shape != (len(idx),) or not np.isfinite(p).all():
        raise SafeStoreError("Model çıktısı eksik veya sonlu değil — tahmin kabul edilmedi")
    return p


# ============================================================================ metrikler (spesifikasyon §2–§4)
def wmetrics(W, y, p, g, pid_inv, k_pat):
    """W: (B, n) kayıt ağırlıkları (nokta tahmini için 1'ler; bootstrap için hasta sayımları).
    Döndürür: her metrik için (B,) dizisi. residual = p − y."""
    W = np.atleast_2d(W).astype(np.float64)
    r = p - y; a = np.abs(r); S = W.sum(1)
    mean = lambda v: (W @ v) / S                                         # noqa: E731
    ym, pm = mean(y), mean(p)
    vy, vp = mean(y * y) - ym ** 2, mean(p * p) - pm ** 2
    cov = mean(y * p) - ym * pm
    out = {"MAE": mean(a), "RMSE": np.sqrt(mean(r * r)), "bias": mean(r), "pearson_r": cov / np.sqrt(vy * vp),
           "eğim_tahmin~yaş": cov / vy, "kesişim_tahmin~yaş": pm - (cov / vy) * ym}
    out["eğim_residual~yaş"] = out["eğim_tahmin~yaş"] - 1.0
    gm = []
    for k in range(7):
        Wk = W * (g == k)
        nk = Wk.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"MAE {GROUPS[k]}"] = (Wk @ a) / nk
            out[f"bias {GROUPS[k]}"] = (Wk @ r) / nk
            out[f"RMSE {GROUPS[k]}"] = np.sqrt((Wk @ (r * r)) / nk)
        gm.append(out[f"MAE {GROUPS[k]}"])
    gm = np.stack(gm, 1)
    out["makro_MAE"] = gm.mean(1)                                       # boş grup varsa NaN (raporda işaretlenir)
    out["en_kötü_grup_MAE"] = gm.max(1)
    Wp = W / k_pat[pid_inv]                                             # hasta düzeyi: her hasta eşit ağırlık
    out["hasta_düzeyi_MAE"] = (Wp @ a) / Wp.sum(1)
    out["hasta_düzeyi_bias"] = (Wp @ r) / Wp.sum(1)
    return out


def evaluate(df: pd.DataFrame, preds: dict, label: str, out_dir: str, fold9_ref: pd.DataFrame | None):
    """df: ecg_id, patient_id, age (+ alt grup sütunları); preds: {(exp, seed): ndarray}. Tüm çıktılar out_dir'e."""
    y = df.age.values.astype(np.float64); g = group_codes(y)
    upid, pid_inv = np.unique(df.patient_id.values, return_inverse=True)
    k_pat = np.bincount(pid_inv).astype(np.float64)
    rng = np.random.default_rng(BOOT_SEED)
    Wb = np.stack([np.bincount(rng.integers(0, len(upid), len(upid)), minlength=len(upid))[pid_inv]
                   for _ in range(N_BOOT)]).astype(np.float64)
    one = np.ones((1, len(y)))

    # tahmin setleri: 9 tekil model + 3 ensemble (ikincil)
    sets = {f"{e}_s{s}": preds[(e, s)] for e in EXPERIMENTS for s in SEEDS}
    for e in EXPERIMENTS:
        sets[f"{e}_ensemble"] = np.mean([preds[(e, s)] for s in SEEDS], 0)

    point = {k: {m: float(v[0]) for m, v in wmetrics(one, y, p, g, pid_inv, k_pat).items()} for k, p in sets.items()}
    boot = {k: wmetrics(Wb, y, p, g, pid_inv, k_pat) for k, p in sets.items()}
    metrics = list(next(iter(point.values())).keys())

    def ci(v):
        """Yüzdelik %95 GA. Bir bootstrap örneğinde metrik tanımsızsa (ör. bir yaş grubu o örneğe hiç hasta düşmediyse)
        o örnek GA'dan atlanır; atlanan örnek sayısı `bootstrap_geçersiz` sütununda raporlanır (spesifikasyon §4)."""
        v = v[np.isfinite(v)]
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)

    def n_bad(v):
        return int((~np.isfinite(v)).sum())

    rows = []
    for k in sets:
        for m in metrics:
            lo, hi = ci(boot[k][m])
            rows.append({"tahmin_seti": k, "metrik": m, "değer": point[k][m], "GA_alt": lo, "GA_üst": hi,
                         "bootstrap_geçersiz": n_bad(boot[k][m])})
    per_set = pd.DataFrame(rows)
    per_set.to_csv(os.path.join(out_dir, "metrikler_model_bazli.csv"), index=False)

    # birincil özet: deney başına 3-seed ortalaması (tekil modellerin metriklerinin ortalaması) + seed SD/min/maks
    rows = []
    for e in EXPERIMENTS:
        for m in metrics:
            vals = np.array([point[f"{e}_s{s}"][m] for s in SEEDS])
            bmean = np.mean([boot[f"{e}_s{s}"][m] for s in SEEDS], 0)
            lo, hi = ci(bmean)
            rows.append({"deney": e, "metrik": m, "3seed_ort": vals.mean(), "GA_alt": lo, "GA_üst": hi,
                         "seed_SD": vals.std(ddof=1), "seed_min": vals.min(), "seed_maks": vals.max(),
                         **{f"s{s}": v for s, v in zip(SEEDS, vals)}})
    per_exp = pd.DataFrame(rows)
    per_exp.to_csv(os.path.join(out_dir, "metrikler_deney_3seed.csv"), index=False)

    # önceden belirlenmiş karşılaştırmalar: E09−E01, E10−E01 (3-seed ortalama farkı, eşleştirilmiş hasta bootstrap'ı)
    rows = []
    for e in ("E09", "E10"):
        for m in metrics:
            a_ = np.array([point[f"{e}_s{s}"][m] for s in SEEDS]); b_ = np.array([point[f"E01_s{s}"][m] for s in SEEDS])
            db = np.mean([boot[f"{e}_s{s}"][m] for s in SEEDS], 0) - np.mean([boot[f"E01_s{s}"][m] for s in SEEDS], 0)
            lo, hi = ci(db)
            rows.append({"karşılaştırma": f"{e}−E01", "metrik": m, "Δ_3seed_ort": a_.mean() - b_.mean(), "GA_alt": lo, "GA_üst": hi,
                         **{f"Δ_s{s}": d for s, d in zip(SEEDS, a_ - b_)}})
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(out_dir, "karsilastirmalar.csv"), index=False)
    dec = []
    for e in ("E09", "E10"):
        c = comp[comp["karşılaştırma"] == f"{e}−E01"].set_index("metrik")
        dm, do = c.loc["makro_MAE"], c.loc["MAE"]
        dec.append({"karşılaştırma": f"{e}−E01", "Δ_makro_MAE": dm["Δ_3seed_ort"], "Δ_makro_GA_üst": dm["GA_üst"],
                    "Δ_genel_MAE": do["Δ_3seed_ort"], "ölçüt1_Δmakro≤−0.40": bool(dm["Δ_3seed_ort"] <= THR_MACRO),
                    "ölçüt2_GA_üst<0": bool(dm["GA_üst"] < 0), "ölçüt3_Δgenel≤+0.20": bool(do["Δ_3seed_ort"] <= THR_OVERALL),
                    "not": "Betimsel. Sonuç ne olursa olsun nihai model değişmez (model_selection_lock.md §2)."})
    pd.DataFrame(dec).to_csv(os.path.join(out_dir, "karar_olcutleri_betimsel.csv"), index=False)

    # alt gruplar (ikincil; yalnız nokta tahmini + E01 3-seed ort. GA)
    sub_rows = []
    subdefs = {"pacing_class": df.pacing_class.values, "sex": df.sex.values, "norm_100": df.norm_100.astype(str).values}
    for col, vals in subdefs.items():
        for v in sorted(set(vals), key=str):
            mask = vals == v
            if mask.sum() == 0:
                continue
            Wm = one * mask; Wbm = Wb * mask
            for e in EXPERIMENTS:
                pm_ = np.mean([wmetrics(Wm, y, preds[(e, s)], g, pid_inv, k_pat)["MAE"][0] for s in SEEDS])
                bm_ = np.mean([wmetrics(Wm, y, preds[(e, s)], g, pid_inv, k_pat)["bias"][0] for s in SEEDS])
                bb = np.mean([wmetrics(Wbm, y, preds[(e, s)], g, pid_inv, k_pat)["MAE"] for s in SEEDS], 0)
                lo, hi = ci(bb)
                sub_rows.append({"alt_grup": col, "değer": v, "etiket": SUBGROUP_LABELS.get(col, {}).get(str(v), str(v)),
                                 "kayıt": int(mask.sum()),
                                 "hasta": int(len(set(df.patient_id.values[mask]))), "deney": e,
                                 "MAE_3seed_ort": pm_, "MAE_GA_alt": lo, "MAE_GA_üst": hi, "bias_3seed_ort": bm_,
                                 "bootstrap_geçersiz": n_bad(bb)})
    pd.DataFrame(sub_rows).to_csv(os.path.join(out_dir, "alt_grup_metrikleri.csv"), index=False)

    # popülasyon tanımı
    pop = {"etiket": label, "kayıt": int(len(df)), "hasta": int(len(upid)),
           "grup_dışı_yaş_kayıt": int((g == -1).sum()),
           "grup_kayıt_sayıları": {GROUPS[k]: int((g == k).sum()) for k in range(7)},
           "boş_yaş_grubu_var": bool(any((g == k).sum() == 0 for k in range(7))),
           "bootstrap": {"tekrar": N_BOOT, "seed": BOOT_SEED, "birim": "hasta (küme)"}}
    if fold9_ref is not None:
        pop["fold9_referans_karşılaştırma"] = fold9_ref
    json.dump(pop, open(os.path.join(out_dir, "populasyon.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return per_exp, comp


# ============================================================================ kilit
def _stat(f):
    p = os.path.join(ROOT, f)
    return f"{os.path.getsize(p)}|{os.path.getmtime(p):.0f}"


def build_lock(carry_from: str | None) -> dict:
    """carry_from verilirse metadata_v2.csv'nin SHA-256'sı o kilitten AKTARILIR (dosya baytları okunmaz); yalnız boyut/mtime alınır."""
    files = {}
    for (e, s), rd in CANDIDATES.items():
        for f in RUN_FILES:
            files[f"{rd}/{f}"] = sha256(os.path.join(ROOT, rd, f))
    for f in PROTOCOL_FILES:
        files[f"reports/final_evaluation_protocol/{f}"] = sha256(os.path.join(PROTO, f))
    for f in REHEARSAL_FILES:
        files[f"reports/final_evaluation_protocol/rehearsal_fold9/{f}"] = sha256(os.path.join(REHEARSAL_OUT, f))
    for f in ("src/final_evaluate.py", "src/models.py", "src/data.py", "configs/base.json",
              "data/processed/v2/manifest_v2_sha256.csv"):
        files[f] = sha256(os.path.join(ROOT, f))
    if carry_from:
        old = json.load(open(carry_from, encoding="utf-8"))
        files[META_KEY] = old["sha256"][META_KEY]
        prov = {"yöntem": "önceki kilitten aktarıldı; bu kilit oluşturulurken metadata baytları OKUNMADI",
                "kaynak_kilit": os.path.relpath(carry_from, ROOT), "kaynak_kilit_sha256": sha256(carry_from),
                "kaynak_kilit_tarihi": old.get("created_at")}
    else:
        files[META_KEY] = sha256(os.path.join(ROOT, META_KEY))
        prov = {"yöntem": "dosya baytlarından hesaplandı"}
    stat_only = {f: _stat(f) for f in ("data/processed/X_filtered_mv.npy", "data/processed/v2/X_supplement_mv.npy", META_KEY)}
    return {"created_at": now(), "version": 3, "status": "KİLİTLİ — fold 10 henüz açılmadı",
            "candidates": {f"{e}_s{s}": rd for (e, s), rd in CANDIDATES.items()},
            "primary": "E01 (3 seed; tekil model metriklerinin ortalaması); popülasyon P0",
            "identical_duplicate_runs": {"E10_s2026": "runs/E10_age_balanced_sampling/seed2026_20261201_190121 "
                                         "(best.pt, tahminler ve epoch metrikleri seed2026_20261201_183838 ile bit düzeyinde aynı)"},
            "metadata_hash_provenance": prov,
            "sha256": files, "size_mtime_not_read": stat_only}


def verify_lock(verbose=True, skip_metadata_hash=False) -> dict:
    lock = json.load(open(LOCK, encoding="utf-8"))
    bad = [f for f, h in lock["sha256"].items()
           if not (skip_metadata_hash and f == META_KEY) and sha256(os.path.join(ROOT, f)) != h]
    bad += [f for f, v in lock["size_mtime_not_read"].items() if _stat(f) != v]
    if bad:
        raise SystemExit(f"KİLİT DOĞRULANAMADI — değişen dosyalar: {bad}")
    if verbose:
        n = len(lock["sha256"]) - (1 if skip_metadata_hash else 0)
        print(f"Kilit doğrulandı: {n} SHA-256 + {len(lock['size_mtime_not_read'])} boyut/mtime"
              f"{' (metadata baytları OKUNMADI; yalnız boyut/mtime)' if skip_metadata_hash else ''}; "
              f"kilit dosyası SHA-256 {sha256(LOCK)}")
    return lock


# ============================================================================ süreç koruması
def _active_evaluators() -> list[int]:
    """Bu süreç dışında çalışan, test modundaki final_evaluate.py süreçleri (PID listesi)."""
    import psutil
    me, found = os.getpid(), []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cl = " ".join(p.info["cmdline"] or [])
        except (psutil.Error, TypeError):
            continue
        if p.info["pid"] != me and "final_evaluate.py" in cl and "--confirm-test-access" in cl:
            found.append(p.info["pid"])
    return found


# ============================================================================ modlar
def rehearsal():
    """Fold 9 provası: aynı hat, aynı metrik kodu. Metadata parça parça ayrıştırılır; fold 10 satırları geçici olarak
    işlenip filtrelenir, saklanmaz/kullanılmaz; test sinyali okunmaz. Kilit varsa kilitli prova dosyalarına DOKUNMAZ:
    çıktılar ayrı bir kontrol klasörüne yazılır (yalnız işlevsel doğrulama)."""
    verify_lock()
    out = REHEARSAL_OUT if not os.path.exists(LOCK) else \
        os.path.join(PROTO, f"rehearsal_fold9_kontrol_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=False if out != REHEARSAL_OUT else True)
    meta = load_meta({"val"})
    ref_va = np.load(os.path.join(ROOT, CANDIDATES[("E01", 42)], "val_idx.npy"))
    df = meta.set_index("idx").loc[ref_va].reset_index()
    store = SafeStore(meta)
    preds, repro = {}, []
    for (e, s), rd in CANDIDATES.items():
        p = predict(os.path.join(ROOT, rd), store, ref_va)
        saved = pd.read_csv(os.path.join(ROOT, rd, "val_predictions.csv")).set_index("ecg_id").loc[df.ecg_id].pred.values
        repro.append({"model": f"{e}_s{s}", "maks_fark_kayıtlı_tahmin": float(np.abs(p - saved).max())})
        preds[(e, s)] = p
    per_exp, comp = evaluate(df, preds, "PROVA — fold 9 (validation; daha önce kullanıldı)", out, None)
    pd.DataFrame(repro).to_csv(os.path.join(out, "yeniden_uretim.csv"), index=False)
    info = {"mode": "rehearsal_fold9", "at": now(), "rows_read": len(store.rows_read),
            "splits_retained": sorted(set(meta.split)), "test_rows_retained_after_filter": int((meta.split == "test").sum()),
            "not": "Metadata parça parça ayrıştırıldı; fold 10 satırları ayrıştırma sırasında geçici olarak işlenip filtrelendi, "
                   "saklanmadı ve kullanılmadı. Test sinyali okunmadı."}
    json.dump(info, open(os.path.join(out, "prova_bilgisi.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False)); print(pd.DataFrame(repro).to_string())


def a6_table(fold9_csv: str, final_dirs: dict) -> pd.DataFrame:
    """A6: fold 9 (prova, kilitli) → fold 10 (P0, P1) betimsel karşılaştırma; deney 3-seed ortalamaları. GA yok (farklı popülasyonlar)."""
    f9 = pd.read_csv(fold9_csv)
    keep = ["MAE", "RMSE", "pearson_r", "bias", "eğim_tahmin~yaş", "eğim_residual~yaş", "makro_MAE", "hasta_düzeyi_MAE"] + \
           [f"MAE {g}" for g in GROUPS] + [f"bias {g}" for g in GROUPS]
    rows = []
    for lab, d in final_dirs.items():
        f10 = pd.read_csv(os.path.join(d, "metrikler_deney_3seed.csv"))
        for e in EXPERIMENTS:
            for m in keep:
                a = f9[(f9.deney == e) & (f9.metrik == m)]["3seed_ort"].item()
                b = f10[(f10.deney == e) & (f10.metrik == m)]["3seed_ort"].item()
                rows.append({"popülasyon_fold10": lab, "deney": e, "metrik": m, "fold9_keşifsel": a, "fold10": b, "fark_10−9": b - a})
    return pd.DataFrame(rows)


def final_test(approval_note: str, rerun_reason: str | None):
    log_path = os.path.join(FINAL_OUT, "ACCESS_LOG.jsonl")
    running = os.path.join(FINAL_OUT, "RUNNING.lock")
    # 1) aktif değerlendirme süreci kontrolü (ZORUNLU; başka bir test-modu süreci varsa çalışmaz)
    others = _active_evaluators()
    if others:
        raise SystemExit(f"Aktif test değerlendirme süreci var (PID {others}). Bitmesini bekleyin; ikinci süreç başlatılamaz.")
    # 2) tek seferlik kuralı
    if os.path.exists(log_path):
        entries = [json.loads(l) for l in open(log_path, encoding="utf-8") if l.strip()]
        if any(e_["event"] == "completed" for e_ in entries):
            raise SystemExit("Nihai test değerlendirmesi zaten TAMAMLANMIŞ. Tekrar çalıştırma reddedildi (tek seferlik).")
        if not rerun_reason:
            raise SystemExit("Önceki erişim tamamlanmamış. Yalnız teknik hata sonrası --rerun-after-technical-failure ile.")
    if os.path.exists(running):
        if not rerun_reason:
            raise SystemExit("RUNNING.lock mevcut (önceki süreç yarım kalmış olabilir). Süreç kontrolü sonrası yalnız --rerun-after-technical-failure ile.")
        os.replace(running, running + f".stale_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}")   # silinmez, arşivlenir
    lock = verify_lock()                                            # tam doğrulama (metadata baytları dahil)
    os.makedirs(FINAL_OUT, exist_ok=True)
    fd = os.open(running, os.O_CREAT | os.O_EXCL | os.O_WRONLY)       # yarış koşuluna karşı atomik
    os.write(fd, json.dumps({"pid": os.getpid(), "at": now()}).encode()); os.close(fd)

    def log(event, **kw):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": event, "at": now(), **kw}, ensure_ascii=False) + "\n")

    import torch
    log("access_started", approval_note=approval_note, rerun_reason=rerun_reason, lock_sha256=sha256(LOCK),
        evaluator_sha256=sha256(os.path.abspath(__file__)), pid=os.getpid(), python=platform.python_version(),
        torch=torch.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    # 3) hasta ayrıklığı (yalnız metadata; sinyal okunmaz)
    trval = load_meta({"train", "val"}); test = load_meta({"test"})
    if set(test.strat_fold) != {10}:
        log("aborted", reason="test satırlarında fold 10 dışı satır"); raise SystemExit("Test fold'u tutarsız — durduruldu")
    overlap = set(test.patient_id) & set(trval.patient_id)
    if overlap:
        log("aborted", reason="test–train/val hasta kesişimi", n=len(overlap)); raise SystemExit("Hasta kesişimi — durduruldu")
    test = test.sort_values("idx").reset_index(drop=True)
    idx = test.idx.values.astype(np.int64)
    # 4) kaynak/satır doğrulaması (sinyal okunmadan) → tahmin (tamlık/sonluluk kontrollü)
    try:
        store = SafeStore(test)
        preds = {(e, s): predict(os.path.join(ROOT, rd), store, idx) for (e, s), rd in CANDIDATES.items()}
    except SafeStoreError as ex:
        log("aborted", reason=f"SafeStore/tahmin bütünlüğü: {ex}"); raise SystemExit(f"Bütünlük hatası — durduruldu: {ex}")
    pred_df = test[["ecg_id", "patient_id", "age", "sex", "pacing_class", "norm_100"]].copy()
    for (e, s), p in preds.items():
        pred_df[f"{e}_s{s}"] = p
    pred_df.to_csv(os.path.join(FINAL_OUT, "test_tahminleri.csv"), index=False)
    log("predictions_written", n_records=len(test), n_patients=int(test.patient_id.nunique()),
        signal_rows_read=len(store.rows_read), predictions_sha256=sha256(os.path.join(FINAL_OUT, "test_tahminleri.csv")))
    # 5) P0 birincil: tüm fold 10 kayıtları; P1 ikincil: eğitim kapsamıyla eşleşen (kesin pacing hariç)
    f9 = os.path.join(REHEARSAL_OUT, "metrikler_deney_3seed.csv")       # kilitli prova çıktısı
    dirs = {}
    for lab, mask in (("P0_tum_test", np.ones(len(test), bool)), ("P1_kesin_pacing_haric", (test.pacing_class != "definite").values)):
        od = os.path.join(FINAL_OUT, lab); os.makedirs(od, exist_ok=True); dirs[lab] = od
        evaluate(test[mask].reset_index(drop=True), {k: v[mask] for k, v in preds.items()}, lab, od, f9)
    a6_table(f9, dirs).to_csv(os.path.join(FINAL_OUT, "A6_fold9_fold10_betimsel.csv"), index=False)
    outs = {os.path.relpath(os.path.join(dp, f), ROOT): sha256(os.path.join(dp, f))
            for dp, _, fs in os.walk(FINAL_OUT) for f in fs if f not in ("ACCESS_LOG.jsonl", "RUNNING.lock")}
    log("completed", outputs_sha256=outs,
        statement="Test metrikleri bir kez üretildi; model seçimi, kalibrasyon veya hiperparametre için kullanılmayacak.")
    log_sha = sha256(log_path)
    open(os.path.join(FINAL_OUT, "ACCESS_LOG.sha256"), "w").write(f"{log_sha}  ACCESS_LOG.jsonl\n")
    os.replace(running, running + ".done")                           # silinmez
    print("Nihai test değerlendirmesi tamamlandı:", FINAL_OUT)
    print("ACCESS_LOG SHA-256 (rapora kaydedilecek):", log_sha)


def main(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--create-lock", action="store_true")
    g.add_argument("--verify-lock", action="store_true")
    g.add_argument("--rehearsal-fold9", action="store_true")
    g.add_argument("--confirm-test-access", action="store_true")
    ap.add_argument("--approval-note")
    ap.add_argument("--rerun-after-technical-failure")
    ap.add_argument("--carry-metadata-hash-from", help="metadata SHA-256'sını bu kilitten aktar (baytlar okunmaz)")
    ap.add_argument("--skip-metadata-hash", action="store_true", help="--verify-lock: metadata baytlarını okuma")
    a = ap.parse_args(argv)
    if a.create_lock:
        if os.path.exists(os.path.join(FINAL_OUT, "ACCESS_LOG.jsonl")):
            raise SystemExit("Test erişimi başlamış; kilit yeniden oluşturulamaz.")
        if os.path.exists(LOCK):
            raise SystemExit("Geçerli bir kilit var. Yeni kilitten önce eski kilit gerekçesiyle arşivlenmeli (üzerine yazılmaz).")
        json.dump(build_lock(a.carry_metadata_hash_from), open(LOCK, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("Kilit yazıldı:", LOCK, sha256(LOCK))
    elif a.verify_lock:
        verify_lock(skip_metadata_hash=a.skip_metadata_hash)
    elif a.rehearsal_fold9:
        rehearsal()
    else:
        if not a.approval_note or len(a.approval_note.strip()) < 10:
            raise SystemExit("Test erişimi için kullanıcı onayını belgeleyen --approval-note gerekli.")
        final_test(a.approval_note, a.rerun_after_technical_failure)
    return 0


if __name__ == "__main__":
    sys.exit(main())
