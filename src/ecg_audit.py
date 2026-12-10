"""
ecg_audit.py
============
PTB-XL ham EKG kayıtları için salt-okunur (read-only) denetim yardımcıları.

Bu modül ham veriyi ASLA değiştirmez; yalnızca okur ve kayıt bazında
teknik kalite istatistikleri üretir. Notebook içinden paralel olarak
çağrılabilmesi için fonksiyonlar modül seviyesinde tanımlanmıştır
(Windows'ta multiprocessing, fonksiyonların import edilebilir olmasını ister).

Üretilen istatistikler klinik yorum içermez; yalnızca sinyalin teknik
bütünlüğünü (NaN/Inf, düz hat, doygunluk, aşırı genlik, gürültü vb.) tanımlar.
"""
from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import welch

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# --- Teknik eşikler (yalnızca denetim/işaretleme amaçlı; kayıt silmek için değil) ---
FLAT_STD_MV = 0.01        # derivasyon std < 0.01 mV  -> düz hat şüphesi
FLAT_RUN_S = 1.0          # >= 1 s boyunca tamamen sabit değer -> düz hat segmenti
SAT_RUN_SAMPLES = 5       # derivasyonun min/max değerinde >= 5 ardışık örnek -> doygunluk/kırpılma şüphesi
EXTREME_MV = 10.0         # |genlik| > 10 mV -> fizyolojik olmayan genlik şüphesi
LOW_BAND_HZ = 0.5         # < 0.5 Hz güç oranı -> baz çizgisi kayması göstergesi
HIGH_BAND_HZ = 40.0       # > 40 Hz güç oranı  -> yüksek frekans gürültü göstergesi


def _longest_run(mask: np.ndarray) -> int:
    """Boolean dizideki en uzun ardışık True dizisinin uzunluğu."""
    if not mask.any():
        return 0
    m = np.concatenate(([0], mask.astype(np.int8), [0]))
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return int((ends - starts).max())


def audit_record(args: tuple[str, str, int]) -> dict:
    """Tek bir WFDB kaydını okuyup teknik denetim istatistiklerini döndürür."""
    base_dir, rel_path, ecg_id = args
    out: dict = {"ecg_id": ecg_id, "read_ok": False, "read_error": ""}
    full = os.path.join(base_dir, rel_path)
    try:
        out["hea_bytes"] = os.path.getsize(full + ".hea")
        out["dat_bytes"] = os.path.getsize(full + ".dat")
        rec = wfdb.rdrecord(full, physical=False)          # ham dijital (int) değerler
    except Exception as exc:                                 # bozuk / eksik dosya
        out["read_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out

    out["read_ok"] = True
    fs = float(rec.fs)
    out["fs"] = fs
    out["sig_len"] = int(rec.sig_len)
    out["n_sig"] = int(rec.n_sig)
    out["duration_s"] = rec.sig_len / fs
    out["lead_names"] = ",".join(rec.sig_name)
    out["units"] = ",".join(sorted(set(rec.units)))
    out["fmt"] = ",".join(sorted(set(map(str, rec.fmt))))
    out["adc_gain"] = ",".join(sorted(set(map(lambda g: f"{g:g}", rec.adc_gain))))
    out["baseline_adc"] = ",".join(sorted(set(map(str, rec.baseline))))

    d = rec.d_signal                                         # (n, 12) int
    out["sha1"] = hashlib.sha1(np.ascontiguousarray(d).tobytes()).hexdigest()

    gain = np.asarray(rec.adc_gain, dtype=float)
    base = np.asarray(rec.baseline, dtype=float)
    x = (d.astype(np.float64) - base) / gain                 # fiziksel birim (mV)

    out["n_nan"] = int(np.isnan(x).sum())
    out["n_inf"] = int(np.isinf(x).sum())
    out["missing_leads"] = ",".join(sorted(set(LEADS) - set(n.upper() for n in rec.sig_name)))

    flat_run_n = int(round(FLAT_RUN_S * fs))
    flat_leads, sat_leads, extreme_leads = [], [], []
    low_ratio, high_ratio = [], []
    for j, name in enumerate(rec.sig_name):
        s = x[:, j]
        std = float(np.nanstd(s))
        out[f"std_{name}"] = std
        out[f"p2p_{name}"] = float(np.nanmax(s) - np.nanmin(s))
        out[f"mean_{name}"] = float(np.nanmean(s))
        out[f"maxabs_{name}"] = float(np.nanmax(np.abs(s)))
        const = np.diff(d[:, j]) == 0
        run_const = _longest_run(const) + 1 if const.any() else 1
        if std < FLAT_STD_MV or run_const >= flat_run_n:
            flat_leads.append(name)
        at_ext = (d[:, j] == d[:, j].max()) | (d[:, j] == d[:, j].min())
        if _longest_run(at_ext) >= SAT_RUN_SAMPLES:
            sat_leads.append(name)
        if out[f"maxabs_{name}"] > EXTREME_MV:
            extreme_leads.append(name)
        f, p = welch(s - s.mean(), fs=fs, nperseg=min(256, len(s)))
        tot = p.sum()
        low_ratio.append(p[f < LOW_BAND_HZ].sum() / tot if tot > 0 else np.nan)
        high_ratio.append(p[f > HIGH_BAND_HZ].sum() / tot if tot > 0 else np.nan)

    out["flat_leads"] = ",".join(flat_leads)
    out["sat_leads"] = ",".join(sat_leads)
    out["extreme_leads"] = ",".join(extreme_leads)
    out["n_flat_leads"] = len(flat_leads)
    out["n_sat_leads"] = len(sat_leads)
    out["n_extreme_leads"] = len(extreme_leads)
    out["lowfreq_ratio_med"] = float(np.nanmedian(low_ratio))
    out["highfreq_ratio_med"] = float(np.nanmedian(high_ratio))
    out["highfreq_ratio_max"] = float(np.nanmax(high_ratio))

    # Einthoven tutarlılığı: II = I + III ve aVR + aVL + aVF = 0 olmalı.
    # Büyük artık (residual) değer, derivasyon karışması / bozuk kayıt göstergesi olabilir.
    idx = {n.upper(): k for k, n in enumerate(rec.sig_name)}
    if all(k in idx for k in ("I", "II", "III", "AVR", "AVL", "AVF")):
        I, II, III = x[:, idx["I"]], x[:, idx["II"]], x[:, idx["III"]]
        ref = np.std(II) + 1e-9
        out["einthoven_resid"] = float(np.std(II - I - III) / ref)
        out["goldberger_resid"] = float(
            np.std(x[:, idx["AVR"]] + x[:, idx["AVL"]] + x[:, idx["AVF"]]) / ref)
    return out


def run_signal_audit(base_dir: str, meta: pd.DataFrame, path_col: str = "filename_lr",
                     n_workers: int | None = None, chunksize: int = 200) -> pd.DataFrame:
    """Tüm kayıtları paralel ve bellek dostu biçimde denetler (sinyaller RAM'de tutulmaz)."""
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 2)
    jobs = [(base_dir, p, int(i)) for i, p in zip(meta.index, meta[path_col])]
    try:
        from tqdm.auto import tqdm
    except ImportError:                                       # tqdm yoksa sessiz çalış
        tqdm = lambda it, **k: it                              # noqa: E731
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(tqdm(ex.map(audit_record, jobs, chunksize=chunksize),
                         total=len(jobs), desc="Sinyal denetimi"))
    return pd.DataFrame(rows).set_index("ecg_id").sort_index()


def file_sha256(path: str, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_row(args: tuple[str, str]) -> tuple[str, int, str]:
    root, rel = args
    p = os.path.join(root, rel)
    return rel.replace("\\", "/"), os.path.getsize(p), file_sha256(p)


def build_raw_manifest(root: str, n_workers: int | None = None) -> pd.DataFrame:
    """Ham veri klasöründeki her dosyanın boyutu ve SHA-256 özeti.
    İleriki aşamalarda ham verinin değişmediğini doğrulamak için referans olarak saklanır."""
    rels = []
    for dp, _, files in os.walk(root):
        for f in files:
            rels.append(os.path.relpath(os.path.join(dp, f), root))
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        rows = list(ex.map(_manifest_row, [(root, r) for r in sorted(rels)], chunksize=500))
    return pd.DataFrame(rows, columns=["path", "bytes", "sha256"])


def load_record_mv(base_dir: str, rel_path: str) -> tuple[np.ndarray, dict]:
    """Görselleştirme için tek kaydı fiziksel birimde (mV) okur: (n_samples, 12)."""
    sig, fields = wfdb.rdsamp(os.path.join(base_dir, rel_path))
    return sig, fields
