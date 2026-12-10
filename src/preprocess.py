"""
preprocess.py
=============
PTB-XL (100 Hz, 12 derivasyon) için tekrarlanabilir ön işleme hattı.

Aşamalar
--------
1. Ham veri bütünlüğü : SHA-256 manifest (önce / sonra karşılaştırılır; ham veri ASLA değiştirilmez).
2. Kohort tanımı      : yaş kuralları + gerekçeli teknik kalite kuralları -> dışlama kaydı (exclusion log).
3. Filtreleme         : Butterworth bant geçiren, SOS biçimi, sıfır-faz (sosfiltfilt).
4. Kayıt              : X (N, 1000, 12) float32 [mV] memory-mapped .npy olarak, parça parça (chunk) yazılır.
5. Normalizasyon      : Veri kopyalanmaz; alternatif şemaların parametreleri YALNIZCA eğitim
                        fold'larından (1-8) hesaplanır ve `apply_normalization` ile anında uygulanır.
6. Bölme + sızıntı    : strat_fold -> train/val/test; hasta ve sinyal düzeyinde çakışma kontrolü.

Komut satırı:
    python src/preprocess.py            # varsayılan yapılandırma ile tüm hattı çalıştırır

Bilimsel ilkeler: test fold'u (10) hiçbir parametre seçiminde kullanılmaz; her dışlama
kimlik + gerekçe ile kaydedilir; tüm çıktılar SHA-256 ile mühürlenir.
"""
from __future__ import annotations

import ast
import dataclasses
import datetime as _dt
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, sosfiltfilt, sosfreqz

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_audit  # noqa: E402  (mevcut, değiştirilmemiş denetim modülü)

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --------------------------------------------------------------------------------------
# Yapılandırma
# --------------------------------------------------------------------------------------
@dataclass
class PreprocessConfig:
    # Veri
    ptbxl_dir: str = "data/ptbxl"
    code15_dir: str = "data/code15"
    out_dir: str = "data/processed"
    audit_dir: str = "reports/audit"
    fs: float = 100.0
    n_samples: int = 1000
    leads: list = field(default_factory=lambda: list(LEADS))

    # Yaş kuralları
    age_privacy_code: int = 300   # HIPAA: >89 yaş 300 olarak kodlanmış
    age_min: int = 18
    age_max: int = 89

    # Bant geçiren filtre (Nyquist = fs/2 = 50 Hz; high_hz < Nyquist olmalı)
    bp_low_hz: float = 0.5        # baz çizgisi kayması; sıfır-faz ile AHA 0.67 Hz sınırının altında
    bp_high_hz: float = 40.0      # kas gürültüsü + 50 Hz şebeke (Nyquist'te) bastırılır
    bp_order: int = 4             # tasarım derecesi (filtfilt ile etkin büyüklük yanıtı |H|^2)
    pad_type: str = "even"        # eğitim fold'larında kenar hatası en düşük seçenek (bkz. rapor)
    pad_len_s: float = 3.0

    # Teknik kalite (kesin dışlama) eşikleri
    einthoven_max: float = 0.10   # std(II-I-III)/std(II) > 0.10 -> fiziksel özdeşlik bozuk
    goldberger_max: float = 0.10  # std(aVR+aVL+aVF)/std(II) > 0.10
    exclude_flat_lead: bool = True
    near_dup_corr: float = 0.99   # derivasyon korelasyonlarının medyanı >= 0.99 -> aynı kayıt

    # Bölme
    train_folds: tuple = (1, 2, 3, 4, 5, 6, 7, 8)
    val_folds: tuple = (9,)
    test_folds: tuple = (10,)

    # Hesaplama
    dtype: str = "float32"
    chunk_size: int = 256
    n_workers: int | None = None

    def abspath(self, p: str) -> str:
        return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------------------
# Filtre
# --------------------------------------------------------------------------------------
def design_bandpass(cfg: PreprocessConfig) -> np.ndarray:
    nyq = cfg.fs / 2.0
    if not (0 < cfg.bp_low_hz < cfg.bp_high_hz < nyq):
        raise ValueError(f"Geçersiz bant: {cfg.bp_low_hz}-{cfg.bp_high_hz} Hz (Nyquist={nyq} Hz)")
    return butter(cfg.bp_order, [cfg.bp_low_hz, cfg.bp_high_hz], btype="bandpass",
                  fs=cfg.fs, output="sos")


def zero_phase_response(cfg: PreprocessConfig, n: int = 8192) -> pd.DataFrame:
    """filtfilt etkin yanıtı: |H(f)|^2, faz = 0."""
    w, h = sosfreqz(design_bandpass(cfg), worN=n, fs=cfg.fs)
    g = np.abs(h) ** 2
    return pd.DataFrame({"freq_hz": w, "gain": g, "gain_db": 20 * np.log10(np.maximum(g, 1e-30))})


def bandpass(x: np.ndarray, sos: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """x: (n_samples, n_leads) mV -> sıfır-faz filtrelenmiş sinyal (float64)."""
    padlen = min(x.shape[0] - 1, int(round(cfg.pad_len_s * cfg.fs)))
    return sosfiltfilt(sos, x, axis=0, padtype=cfg.pad_type, padlen=padlen)


# --------------------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------------------
def load_metadata(cfg: PreprocessConfig) -> pd.DataFrame:
    base = cfg.abspath(cfg.ptbxl_dir)
    meta = pd.read_csv(os.path.join(base, "ptbxl_database.csv"), index_col="ecg_id")
    scp = pd.read_csv(os.path.join(base, "scp_statements.csv"), index_col=0)
    diag = scp[scp.diagnostic == 1]
    codes = meta.scp_codes.apply(ast.literal_eval)
    meta["superclasses"] = codes.apply(
        lambda d: "|".join(sorted({diag.loc[k, "diagnostic_class"] for k in d if k in diag.index})))
    meta["norm_100"] = codes.apply(lambda d: d.get("NORM", 0.0) == 100.0)
    meta["pacemaker_flag"] = meta.pacemaker.notna()
    for c in ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats"]:
        meta[f"{c}_flag"] = meta[c].notna()
    meta["patient_id"] = meta.patient_id.astype("int64")
    return meta


# --------------------------------------------------------------------------------------
# Sinyal düzeyinde kopya / yakın kopya tespiti
# --------------------------------------------------------------------------------------
def _read_mv(base: str, rel: str) -> np.ndarray:
    return wfdb.rdsamp(os.path.join(base, rel))[0]


def _pair_corr(args) -> tuple[int, int, float]:
    base, i, ri, j, rj = args
    a, b = _read_mv(base, ri), _read_mv(base, rj)
    c = [np.corrcoef(a[:, k], b[:, k])[0, 1] for k in range(a.shape[1])]
    return i, j, float(np.nanmedian(c))


def find_near_duplicates(meta: pd.DataFrame, audit: pd.DataFrame, cfg: PreprocessConfig,
                         nn_radius: float = 0.05) -> pd.DataFrame:
    """Aday çiftler: (a) aynı hastanın tüm kayıt çiftleri, (b) farklı hastalar arasında
    derivasyon std/p2p imzası çok yakın olan en yakın komşular. Adaylar ham sinyal
    korelasyonuyla doğrulanır (derivasyon korelasyonlarının medyanı)."""
    from sklearn.neighbors import NearestNeighbors
    base = cfg.abspath(cfg.ptbxl_dir)
    pairs = set()
    for _, g in meta.groupby("patient_id"):
        ids = sorted(g.index)
        pairs.update((ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids)))
    feat = np.log(audit[[f"std_{l}" for l in LEADS] + [f"p2p_{l}" for l in LEADS]]
                  .clip(lower=1e-4).loc[meta.index].values)
    nn = NearestNeighbors(n_neighbors=2).fit(feat)
    dist, idx = nn.kneighbors(feat)
    ids = meta.index.values
    for k in np.where(dist[:, 1] < nn_radius)[0]:
        a, b = sorted((int(ids[k]), int(ids[idx[k, 1]])))
        pairs.add((a, b))
    jobs = [(base, a, meta.loc[a, "filename_lr"], b, meta.loc[b, "filename_lr"]) for a, b in sorted(pairs)]
    with ProcessPoolExecutor(max_workers=_n_workers(cfg)) as ex:
        res = list(ex.map(_pair_corr, jobs, chunksize=64))
    df = pd.DataFrame(res, columns=["ecg_id_a", "ecg_id_b", "median_lead_corr"])
    df["same_patient"] = (meta.loc[df.ecg_id_a, "patient_id"].values
                          == meta.loc[df.ecg_id_b, "patient_id"].values)
    df["n_candidates_checked"] = len(df)
    return df[df.median_lead_corr >= cfg.near_dup_corr].reset_index(drop=True), len(jobs)


# --------------------------------------------------------------------------------------
# Kohort / dışlama
# --------------------------------------------------------------------------------------
REASON_TEXT = {
    "AGE_MISSING": "Yaş bilgisi eksik veya sayısal değil",
    "AGE_PRIVACY_300": "Yaş=300: HIPAA gizlilik kodu (>89 yaş); gerçek yaş bilinmiyor",
    "AGE_UNDER_18": "18 yaş altı: kalp yaşı kavramı yetişkinler için tanımlı",
    "AGE_OUT_OF_RANGE": "Yaş 18-89 aralığı dışında (300 dışı)",
    "TECH_UNREADABLE": "Kayıt WFDB ile okunamadı",
    "TECH_NAN_INF": "Sinyalde NaN/Inf",
    "TECH_SHAPE": "Örnekleme frekansı / uzunluk / derivasyon sayısı beklenenden farklı",
    "TECH_MISSING_LEAD": "Eksik derivasyon",
    "TECH_FLAT_LEAD": "En az bir derivasyon düz hat (std<0.01 mV veya >=1 s sabit): elektrot kopması",
    "TECH_LIMB_LEAD_INCONSISTENT": "Einthoven/Goldberger özdeşliği bozuk (>%10): uzuv derivasyonu bozulması",
    "DUP_EXACT": "Birebir aynı sinyal (SHA-1); ilk kayıt tutuldu",
    "DUP_NEAR": "Aynı kaydın yakın kopyası (derivasyon korelasyon medyanı >= 0.99); ilk kayıt tutuldu",
    "DUP_NEAR_CROSS_PATIENT": "Farklı hastalara ait yakın kopya: etiket belirsiz, tüm kopyalar dışlandı",
}
REASON_PRIORITY = list(REASON_TEXT)


def define_cohort(meta: pd.DataFrame, audit: pd.DataFrame, near_dups: pd.DataFrame,
                  cfg: PreprocessConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Her kayıt için dışlama nedenleri (birden çok olabilir) ve yumuşak kalite bayrakları.
    Dönüş: (meta + bayraklar + 'included', exclusion_log)."""
    m = meta.copy()
    a = audit.reindex(m.index)
    reasons: dict[int, list[str]] = {i: [] for i in m.index}

    def add(mask, code):
        for i in m.index[np.asarray(mask, dtype=bool)]:
            reasons[i].append(code)

    age = pd.to_numeric(m.age, errors="coerce")
    add(age.isna(), "AGE_MISSING")
    add(age == cfg.age_privacy_code, "AGE_PRIVACY_300")
    add(age < cfg.age_min, "AGE_UNDER_18")
    add(age.notna() & (age != cfg.age_privacy_code) & (age > cfg.age_max), "AGE_OUT_OF_RANGE")

    add(~a.read_ok.fillna(False).astype(bool), "TECH_UNREADABLE")
    add((a.n_nan.fillna(0) + a.n_inf.fillna(0)) > 0, "TECH_NAN_INF")
    add(a.read_ok.fillna(False).astype(bool) & ((a.fs != cfg.fs) | (a.sig_len != cfg.n_samples)
                                                | (a.n_sig != len(cfg.leads))), "TECH_SHAPE")
    add(a.missing_leads.fillna("").astype(str).str.len() > 0, "TECH_MISSING_LEAD")
    if cfg.exclude_flat_lead:
        add(a.n_flat_leads.fillna(0) > 0, "TECH_FLAT_LEAD")
    add((a.einthoven_resid > cfg.einthoven_max) | (a.goldberger_resid > cfg.goldberger_max),
        "TECH_LIMB_LEAD_INCONSISTENT")

    dup = a.sha1.duplicated(keep="first") & a.sha1.notna()
    add(dup, "DUP_EXACT")
    for _, r in near_dups.iterrows():
        if r.same_patient:
            reasons[int(r.ecg_id_b)].append("DUP_NEAR")
        else:
            reasons[int(r.ecg_id_a)].append("DUP_NEAR_CROSS_PATIENT")
            reasons[int(r.ecg_id_b)].append("DUP_NEAR_CROSS_PATIENT")

    m["exclusion_reasons"] = [";".join(sorted(set(reasons[i]), key=REASON_PRIORITY.index)) for i in m.index]
    m["included"] = m.exclusion_reasons == ""

    # Yumuşak bayraklar: kayıt tutulur, ileride duyarlılık analizi için işaretlenir
    m["flag_pacemaker"] = m.pacemaker_flag
    m["flag_plateau_at_extreme"] = a.n_sat_leads.fillna(0) > 0
    m["flag_extreme_amplitude"] = a.n_extreme_leads.fillna(0) > 0
    m["flag_noise_annotation"] = m[["baseline_drift_flag", "static_noise_flag",
                                    "burst_noise_flag", "electrodes_problems_flag"]].any(axis=1)

    ex = m.loc[~m.included, ["patient_id", "age", "sex", "strat_fold", "filename_lr", "exclusion_reasons"]].copy()
    ex["primary_reason"] = ex.exclusion_reasons.str.split(";").str[0]
    ex["primary_reason_text"] = ex.primary_reason.map(REASON_TEXT)
    return m, ex.reset_index()


# --------------------------------------------------------------------------------------
# Bölme ve sızıntı kontrolü
# --------------------------------------------------------------------------------------
def assign_split(fold: pd.Series, cfg: PreprocessConfig) -> pd.Series:
    s = pd.Series("unassigned", index=fold.index)
    s[fold.isin(cfg.train_folds)] = "train"
    s[fold.isin(cfg.val_folds)] = "val"
    s[fold.isin(cfg.test_folds)] = "test"
    return s


def leakage_report(m: pd.DataFrame, audit: pd.DataFrame, near_dups: pd.DataFrame) -> dict:
    inc = m[m.included]
    per_patient = inc.groupby("patient_id").split.nunique()
    sha = audit.reindex(inc.index).sha1
    sha_split = pd.DataFrame({"sha1": sha, "split": inc.split}).groupby("sha1").split.nunique()
    nd = near_dups.copy()
    nd_inc = nd[nd.ecg_id_a.isin(inc.index) & nd.ecg_id_b.isin(inc.index)]
    cross = nd_inc[inc.split.reindex(nd_inc.ecg_id_a).values != inc.split.reindex(nd_inc.ecg_id_b).values]
    return {
        "n_patients_included": int(inc.patient_id.nunique()),
        "patients_in_multiple_splits": int((per_patient > 1).sum()),
        "patients_in_multiple_folds_raw": int((m.groupby("patient_id").strat_fold.nunique() > 1).sum()),
        "identical_signals_across_splits": int((sha_split > 1).sum()),
        "near_duplicate_pairs_remaining_after_exclusion": int(len(nd_inc)),
        "near_duplicate_pairs_across_splits": int(len(cross)),
        "leakage_free": bool((per_patient > 1).sum() == 0 and (sha_split > 1).sum() == 0 and len(cross) == 0),
    }


# --------------------------------------------------------------------------------------
# Sinyal işleme (parça parça, paralel)
# --------------------------------------------------------------------------------------
def _n_workers(cfg: PreprocessConfig) -> int:
    return cfg.n_workers or max(1, (os.cpu_count() or 2) - 2)


def _process_chunk(args) -> tuple[int, np.ndarray, list[dict]]:
    start, base, rels, ecg_ids, cfg_dict = args
    cfg = PreprocessConfig(**cfg_dict)
    sos = design_bandpass(cfg)
    out = np.empty((len(rels), cfg.n_samples, len(cfg.leads)), dtype=cfg.dtype)
    stats = []
    for k, (rel, eid) in enumerate(zip(rels, ecg_ids)):
        sig, fields = wfdb.rdsamp(os.path.join(base, rel))
        if [n.upper() for n in fields["sig_name"]] != cfg.leads or sig.shape != (cfg.n_samples, len(cfg.leads)):
            raise RuntimeError(f"ecg_id={eid}: beklenmeyen derivasyon sırası/şekli {sig.shape}")
        f = bandpass(sig, sos, cfg)
        out[k] = f.astype(cfg.dtype)
        raw_c = sig - sig.mean(axis=0)
        st = {"ecg_id": int(eid)}
        for j, ld in enumerate(cfg.leads):
            pr, pf = float((raw_c[:, j] ** 2).mean()), float((f[:, j] ** 2).mean())
            st[f"rms_raw_{ld}"] = np.sqrt(pr)
            st[f"rms_filt_{ld}"] = np.sqrt(pf)
            st[f"corr_{ld}"] = float(np.corrcoef(raw_c[:, j], f[:, j])[0, 1]) if pr > 0 and pf > 0 else np.nan
        st["max_abs_filt_mv"] = float(np.abs(f).max())
        st["any_nonfinite_out"] = bool(~np.isfinite(out[k]).all())
        stats.append(st)
    return start, out, stats


def process_signals(meta_inc: pd.DataFrame, cfg: PreprocessConfig, out_file: str) -> pd.DataFrame:
    """Dahil edilen kayıtları filtreler ve (N, n_samples, 12) memmap .npy dosyasına yazar.
    Bellekte aynı anda en fazla birkaç parça (chunk) bulunur."""
    base = cfg.abspath(cfg.ptbxl_dir)
    n = len(meta_inc)
    X = np.lib.format.open_memmap(out_file, mode="w+", dtype=cfg.dtype,
                                  shape=(n, cfg.n_samples, len(cfg.leads)))
    rels, ids = meta_inc.filename_lr.tolist(), meta_inc.index.tolist()
    jobs = [(s, base, rels[s:s + cfg.chunk_size], ids[s:s + cfg.chunk_size], cfg.to_dict())
            for s in range(0, n, cfg.chunk_size)]
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda it, **k: it  # noqa: E731
    stats = []
    with ProcessPoolExecutor(max_workers=_n_workers(cfg)) as ex:
        for start, arr, st in tqdm(ex.map(_process_chunk, jobs), total=len(jobs), desc="Filtreleme"):
            X[start:start + len(arr)] = arr
            stats.extend(st)
    X.flush()
    del X
    return pd.DataFrame(stats).set_index("ecg_id")


# --------------------------------------------------------------------------------------
# Normalizasyon (yalnızca eğitim fold'larından istatistik)
# --------------------------------------------------------------------------------------
def compute_norm_stats(X: np.ndarray, train_rows: np.ndarray, chunk: int = 1024) -> dict:
    """Parça parça, float64 biriktiricilerle derivasyon bazında ve global ortalama/std."""
    n_leads = X.shape[2]
    s1, s2, cnt = np.zeros(n_leads), np.zeros(n_leads), 0
    train_rows = np.sort(train_rows)
    for k in range(0, len(train_rows), chunk):
        x = np.asarray(X[train_rows[k:k + chunk]], dtype=np.float64)
        s1 += x.sum(axis=(0, 1))
        s2 += (x ** 2).sum(axis=(0, 1))
        cnt += x.shape[0] * x.shape[1]
    mean = s1 / cnt
    std = np.sqrt(s2 / cnt - mean ** 2)
    gmean = s1.sum() / (cnt * n_leads)
    gstd = float(np.sqrt(s2.sum() / (cnt * n_leads) - gmean ** 2))
    return {"n_train_records": int(len(train_rows)), "n_values_per_lead": int(cnt),
            "per_lead_mean": mean.tolist(), "per_lead_std": std.tolist(),
            "global_mean": float(gmean), "global_std": gstd}


NORM_SCHEMES = {
    "none": "Filtrelenmiş mV; ölçekleme yok",
    "global": "Tüm derivasyonlar tek bir eğitim std'sine bölünür; derivasyonlar arası ve kayıtlar arası genlik oranları korunur",
    "per_lead_dataset": "Her derivasyon eğitim kümesi ortalama/std'si ile standartlaştırılır; kayıtlar arası genlik farkları korunur (önerilen)",
    "per_record_per_lead": "Her kaydın her derivasyonu kendi içinde z-skora çevrilir; mutlak genlik bilgisi KAYBOLUR",
}


def apply_normalization(x: np.ndarray, scheme: str, stats: dict, eps: float = 1e-6) -> np.ndarray:
    """x: (..., n_samples, n_leads). Kopya üretir; memmap'i değiştirmez."""
    x = np.asarray(x, dtype=np.float32)
    if scheme == "none":
        return x.copy()
    if scheme == "global":
        return (x - stats["global_mean"]) / stats["global_std"]
    if scheme == "per_lead_dataset":
        return (x - np.asarray(stats["per_lead_mean"], np.float32)) / np.asarray(stats["per_lead_std"], np.float32)
    if scheme == "per_record_per_lead":
        return (x - x.mean(axis=-2, keepdims=True)) / (x.std(axis=-2, keepdims=True) + eps)
    raise ValueError(f"Bilinmeyen şema: {scheme}")


# --------------------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------------------
def env_info() -> dict:
    import importlib.metadata as md
    pk = {}
    for p in ["numpy", "pandas", "scipy", "wfdb", "scikit-learn", "torch", "lifelines", "matplotlib"]:
        try:
            pk[p] = md.version(p)
        except md.PackageNotFoundError:
            pk[p] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": pk}


def verify_manifest(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    j = before.merge(after, on="path", how="outer", suffixes=("_before", "_after"), indicator=True)
    changed = j[(j._merge == "both") & (j.sha256_before != j.sha256_after)]
    return {"n_files_before": int(len(before)), "n_files_after": int(len(after)),
            "n_missing_after": int((j._merge == "left_only").sum()),
            "n_new_after": int((j._merge == "right_only").sum()),
            "n_changed": int(len(changed)),
            "unchanged": bool(len(changed) == 0 and (j._merge != "both").sum() == 0)}


def _json(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------------------
# Ana hat
# --------------------------------------------------------------------------------------
def run(cfg: PreprocessConfig | None = None) -> dict:
    cfg = cfg or PreprocessConfig()
    t0 = _dt.datetime.now()
    out = cfg.abspath(cfg.out_dir)
    audit_dir = cfg.abspath(cfg.audit_dir)
    os.makedirs(out, exist_ok=True)
    os.makedirs(audit_dir, exist_ok=True)
    data_root = cfg.abspath("data")

    # 1) Ham veri manifest (önce)
    def raw_manifest():
        parts = []
        for sub in (cfg.ptbxl_dir, cfg.code15_dir):
            mf = ecg_audit.build_raw_manifest(cfg.abspath(sub), n_workers=_n_workers(cfg))
            mf["path"] = os.path.relpath(cfg.abspath(sub), data_root).replace("\\", "/") + "/" + mf.path
            parts.append(mf)
        return pd.concat(parts, ignore_index=True)

    print("[1/7] Ham veri SHA-256 manifest (önce)...")
    mf_before = raw_manifest()

    # 2) Metadata + sinyal denetimi
    print("[2/7] Metadata ve sinyal denetimi...")
    meta = load_metadata(cfg)
    audit_csv = os.path.join(audit_dir, "signal_audit.csv")
    if os.path.exists(audit_csv):
        audit = pd.read_csv(audit_csv, index_col="ecg_id", keep_default_na=False,
                            na_values=["NaN", "nan"])
        if set(audit.index) != set(meta.index):
            raise RuntimeError("signal_audit.csv metadata ile eşleşmiyor; denetimi yeniden çalıştırın.")
    else:
        audit = ecg_audit.run_signal_audit(cfg.abspath(cfg.ptbxl_dir), meta)
        audit.to_csv(audit_csv)

    # 3) Yakın kopyalar + kohort
    print("[3/7] Yakın kopya taraması ve kohort tanımı...")
    near, n_checked = find_near_duplicates(meta, audit, cfg)
    m, exlog = define_cohort(meta, audit, near, cfg)
    m["split"] = assign_split(m.strat_fold, cfg)
    inc = m[m.included].sort_index()

    # 4) Sinyal işleme -> memmap
    print(f"[4/7] {len(inc)} kayıt filtreleniyor ve yazılıyor...")
    x_file = os.path.join(out, "X_filtered_mv.npy")
    fstats = process_signals(inc, cfg, x_file)
    fstats.to_csv(os.path.join(out, "filter_stats.csv"))

    # 5) y, metadata, normalizasyon
    print("[5/7] Etiketler, metadata ve normalizasyon istatistikleri...")
    y = inc.age.values.astype(np.float32)
    np.save(os.path.join(out, "y_age.npy"), y)
    meta_cols = ["patient_id", "age", "sex", "strat_fold", "split", "filename_lr", "superclasses", "norm_100",
                 "flag_pacemaker", "flag_plateau_at_extreme", "flag_extreme_amplitude", "flag_noise_annotation",
                 "baseline_drift_flag", "static_noise_flag", "burst_noise_flag", "electrodes_problems_flag",
                 "extra_beats_flag", "device", "site", "recording_date", "scp_codes"]
    md_out = inc[meta_cols].copy()
    md_out.insert(0, "row", np.arange(len(inc)))
    md_out.to_csv(os.path.join(out, "metadata.csv"))
    X = np.load(x_file, mmap_mode="r")
    train_rows = md_out.row[md_out.split == "train"].values
    nstats = compute_norm_stats(X, train_rows)
    nstats["leads"] = cfg.leads
    nstats["schemes"] = NORM_SCHEMES
    nstats["computed_on"] = "yalnızca train (fold 1-8); val/test kullanılmadı"
    _json(nstats, os.path.join(out, "normalization_stats.json"))

    # 6) Bölme + sızıntı + kalite/dışlama kayıtları
    print("[6/7] Bölme ve sızıntı kontrolü...")
    leak = leakage_report(m, audit, near)
    md_out[["patient_id", "strat_fold", "split"]].to_csv(os.path.join(out, "splits.csv"))
    exlog.to_csv(os.path.join(out, "exclusion_log.csv"), index=False)
    near.to_csv(os.path.join(out, "near_duplicates.csv"), index=False)
    qcols = ["included", "exclusion_reasons", "flag_pacemaker", "flag_plateau_at_extreme",
             "flag_extreme_amplitude", "flag_noise_annotation"]
    qf = m[qcols].join(audit[["n_flat_leads", "flat_leads", "n_sat_leads", "sat_leads", "n_extreme_leads",
                              "extreme_leads", "einthoven_resid", "goldberger_resid",
                              "lowfreq_ratio_med", "highfreq_ratio_med", "sha1"]])
    qf.to_csv(os.path.join(out, "quality_flags.csv"))

    # 7) Ham veri manifest (sonra) + çıktı manifest + run info
    print("[7/7] Bütünlük doğrulaması ve manifestler...")
    mf_after = raw_manifest()
    raw_check = verify_manifest(mf_before, mf_after)
    mf_before.to_csv(os.path.join(out, "raw_manifest_sha256.csv"), index=False)
    if not raw_check["unchanged"]:
        raise RuntimeError(f"HAM VERİ DEĞİŞMİŞ: {raw_check}")

    t1 = _dt.datetime.now()
    run_info = {
        "processed_at": t1.isoformat(timespec="seconds"),
        "duration_s": round((t1 - t0).total_seconds(), 1),
        "config": cfg.to_dict(),
        "filter": {"type": "Butterworth bant geçiren, SOS, sıfır-faz sosfiltfilt",
                   "nyquist_hz": cfg.fs / 2, "sos_sections": int(design_bandpass(cfg).shape[0])},
        "environment": env_info(),
        "counts": {"raw_records": int(len(meta)), "included": int(len(inc)), "excluded": int(len(exlog)),
                   "excluded_by_primary_reason": exlog.primary_reason.value_counts().to_dict(),
                   "split_records": inc.split.value_counts().to_dict(),
                   "near_dup_candidate_pairs_checked": int(n_checked)},
        "X": {"file": "X_filtered_mv.npy", "shape": list(X.shape), "dtype": str(X.dtype), "unit": "mV",
              "bytes": int(os.path.getsize(x_file))},
        "y": {"file": "y_age.npy", "min": float(y.min()), "max": float(y.max()), "mean": float(y.mean())},
        "filter_output_nonfinite_records": int(fstats.any_nonfinite_out.sum()),
        "leakage": leak,
        "raw_data_integrity": raw_check,
    }
    del X
    _json(run_info, os.path.join(out, "run_info.json"))
    _json(cfg.to_dict(), os.path.join(out, "preprocess_config.json"))

    outs = sorted(f for f in os.listdir(out) if f != "processed_manifest_sha256.csv")
    pd.DataFrame([(f, os.path.getsize(os.path.join(out, f)), ecg_audit.file_sha256(os.path.join(out, f)))
                  for f in outs], columns=["file", "bytes", "sha256"]
                 ).to_csv(os.path.join(out, "processed_manifest_sha256.csv"), index=False)
    print(json.dumps(run_info["counts"], indent=2, ensure_ascii=False))
    print("Sızıntı:", leak)
    print("Ham veri bütünlüğü:", raw_check)
    return run_info


if __name__ == "__main__":
    run()
