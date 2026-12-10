"""
cohort_v2.py
============
Birincil modelleme kohortu v2. v1 çıktıları (data/processed/*) DEĞİŞTİRİLMEZ; tüm yeni dosyalar
data/processed/v2/ altına yazılır.

v2 değişiklikleri
-----------------
1. Teknik dışlama incelemesi: v1'de yalnızca TECH_LIMB_LEAD_INCONSISTENT ile dışlanan ve pacing olmayan
   5 aday kayıt (2166, 2525, 6965, 12591, 18767) yeniden değerlendirilir.
   Geri alma kuralı (hepsi sağlanmalı):
     R1  v1 dışlama nedeni yalnızca TECH_LIMB_LEAD_INCONSISTENT
     R2  bağımsız kesin kalite sorunu yok (okuma, NaN/Inf, şekil, eksik/düz derivasyon, kopya, yaş)
     R3  ham sinyalde 1–9 s penceresindeki Einthoven/Goldberger artığı <= v1 eşiği (0.10)
     R4  model girdisinde (0.5–40 Hz filtreli, 1–9 s) göreli artık, dahil edilmiş train kayıtlarında
         gözlenen en büyük değeri aşmaz (filtre geçici yanıtıyla pencereye sızma kontrolü)
   Geri alınan kayıtlar için sinyal, v1 ile birebir aynı fonksiyonla (preprocess.bandpass) üretilip
   ayrı bir ek dosyaya (X_supplement_mv.npy) yazılır; X_filtered_mv.npy değişmez.
2. Kalp pili sınıflandırması:
     definite : pacemaker sütunu açıkça "pacemaker" içerir VEYA scp_codes'ta PACE kodu var
     possible : pacemaker sütunu dolu ama belirsiz metin (ör. "ja, nan", "PACE????", "?") ve PACE kodu yok
     none     : diğerleri

Çalıştırma:  python src/cohort_v2.py
"""
from __future__ import annotations

import ast
import datetime as _dt
import json
import os
import sys

import numpy as np
import pandas as pd
import wfdb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_audit  # noqa: E402
import preprocess as pp  # noqa: E402

ROOT = pp.PROJECT_ROOT
P1 = os.path.join(ROOT, "data", "processed")
P2 = os.path.join(P1, "v2")
PTBXL = os.path.join(ROOT, "data", "ptbxl")
CANDIDATES = [2166, 2525, 6965, 12591, 18767]
WIN = slice(100, 900)


def limb_residual(x: np.ndarray) -> tuple[float, float]:
    """(göreli artık = max_k std(r_k)/std(II), mutlak max|r| mV) — x: (T, 12)."""
    I, II, III, aVR, aVL, aVF = (x[:, k] for k in range(6))
    R = np.c_[III - (II - I), aVR + (I + II) / 2, aVL - (I - II / 2), aVF - (II - I / 2)]
    return float(R.std(0).max() / (II.std() + 1e-12)), float(np.abs(R).max())


def pacing_classes(raw: pd.DataFrame) -> pd.DataFrame:
    txt = raw.pacemaker.fillna("").astype(str)
    code = raw.scp_codes.apply(lambda s: "PACE" in ast.literal_eval(s))
    explicit = txt.str.lower().str.contains("pacemaker")
    col = raw.pacemaker.notna()
    cls = np.where(explicit | code, "definite", np.where(col, "possible", "none"))
    return pd.DataFrame({"pm_text": raw.pacemaker, "pm_explicit_text": explicit, "pm_scp_code": code,
                         "pacing_class": cls}, index=raw.index)


def review_candidates(raw, ex1, audit, near, X1, md1, cfg) -> tuple[pd.DataFrame, float]:
    sos = pp.design_bandpass(cfg)
    # R4 referansı: dahil edilmiş TÜM train kayıtlarının filtreli 1–9 s göreli artık dağılımı
    tr = np.sort(md1.row[md1.split == "train"].values)
    rel = []
    for k in range(0, len(tr), 2048):
        x = np.asarray(X1[tr[k:k + 2048], WIN, :6], np.float64)
        I, II, III, aVR, aVL, aVF = (x[:, :, j] for j in range(6))
        R = np.stack([III - (II - I), aVR + (I + II) / 2, aVL - (I - II / 2), aVF - (II - I / 2)], -1)
        rel.append(R.std(1).max(1) / II.std(1))
    rel = np.concatenate(rel)
    ref_max = float(rel.max())

    pcls = pacing_classes(raw)
    rows = []
    for e in CANDIDATES:
        a = audit.loc[e]
        sig = wfdb.rdsamp(os.path.join(PTBXL, raw.loc[e, "filename_lr"]))[0]
        f = pp.bandpass(sig, sos, cfg)
        raw_full_rel, _ = limb_residual(sig)
        raw_win_rel, raw_win_abs = limb_residual(sig[WIN])
        f_win_rel, f_win_abs = limb_residual(f[WIN])
        I, II, III, aVR, aVL, aVF = (sig[:, k] for k in range(6))
        R = np.c_[III - (II - I), aVR + (I + II) / 2, aVL - (I - II / 2), aVF - (II - I / 2)]
        bad = np.where(np.abs(R).max(1) > 0.02)[0]
        reasons = ex1.loc[e, "exclusion_reasons"]
        indep = {
            "okuma/NaN/Inf/şekil": bool((not a.read_ok) or a.n_nan or a.n_inf or a.sig_len != 1000 or a.n_sig != 12),
            "eksik derivasyon": bool(str(a.missing_leads) not in ("", "nan")),
            "düz hat": bool(a.n_flat_leads > 0),
            "kopya": bool(((near.ecg_id_a == e) | (near.ecg_id_b == e)).any()),
            "yaş kuralı": bool(not (18 <= raw.loc[e, "age"] <= 89)),
            "kesin/olası pacing": bool(pcls.loc[e, "pacing_class"] != "none"),
            "elektrot notu": bool(pd.notna(raw.loc[e, "electrodes_problems"])),
        }
        soft = {"plato": int(a.n_sat_leads), "aşırı genlik": int(a.n_extreme_leads),
                "gürültü notu": bool(raw.loc[e, ["baseline_drift", "static_noise", "burst_noise"]].notna().any()),
                "extra_beats notu": raw.loc[e, "extra_beats"] if pd.notna(raw.loc[e, "extra_beats"]) else ""}
        R1 = reasons == "TECH_LIMB_LEAD_INCONSISTENT"
        R2 = not any(indep.values())
        R3 = raw_win_rel <= cfg.einthoven_max
        R4 = f_win_rel <= ref_max
        ok = R1 and R2 and R3 and R4
        if ok:
            why = (f"İhlal yalnızca pencere dışında (örnek {bad.min()}–{bad.max()} = {bad.min()/100:.2f}–{(bad.max()+1)/100:.2f} s); "
                   f"model girdisinde (filtreli 1–9 s) göreli artık {f_win_rel:.4f} ≤ dahil train maksimumu {ref_max:.4f}; "
                   "bağımsız kalite sorunu yok → birincil kapsama geri alındı.")
        else:
            failed = [n for n, v in [("R1", R1), ("R2", R2), ("R3", R3), ("R4", R4)] if not v]
            why = (f"Dışarıda bırakıldı (sağlanmayan: {failed}). İhlal ham sinyalde pencere dışında "
                   f"(örnek {bad.min()}–{bad.max()}), ancak 0.5 Hz yüksek geçirenin geçici yanıtıyla model girdisine sızıyor: "
                   f"filtreli 1–9 s göreli artık {f_win_rel:.4f} > dahil train maksimumu {ref_max:.4f} "
                   f"(mutlak {f_win_abs*1000:.1f} µV).")
        rows.append({"ecg_id": e, "patient_id": int(raw.loc[e, "patient_id"]), "age": raw.loc[e, "age"],
                     "strat_fold": int(raw.loc[e, "strat_fold"]), "v1_reasons": reasons,
                     "ihlal_örnek_aralığı": f"{bad.min()}-{bad.max()}",
                     "ham_tüm_kayıt_göreli": raw_full_rel, "ham_1-9s_göreli": raw_win_rel,
                     "filtreli_1-9s_göreli": f_win_rel, "filtreli_1-9s_mutlak_µV": f_win_abs * 1000,
                     "bağımsız_kesin_sorun": ";".join(k for k, v in indep.items() if v) or "yok",
                     "yumuşak_bayraklar": json.dumps(soft, ensure_ascii=False),
                     "R1": R1, "R2": R2, "R3": R3, "R4": R4,
                     "karar": "reinstated" if ok else "excluded", "gerekçe": why})
    return pd.DataFrame(rows).set_index("ecg_id"), ref_max, rel


def run() -> dict:
    t0 = _dt.datetime.now()
    os.makedirs(P2, exist_ok=True)
    if os.path.exists(os.path.join(P2, "metadata_v2.csv")):
        raise RuntimeError("data/processed/v2 zaten var; üzerine yazılmaz. Yeniden üretmek için klasörü elle taşıyın.")
    cfg = pp.PreprocessConfig(**json.load(open(os.path.join(P1, "preprocess_config.json"), encoding="utf-8")))
    raw = pp.load_metadata(cfg)
    md1 = pd.read_csv(os.path.join(P1, "metadata.csv"), index_col="ecg_id")
    ex1 = pd.read_csv(os.path.join(P1, "exclusion_log.csv"), index_col="ecg_id")
    near = pd.read_csv(os.path.join(P1, "near_duplicates.csv"))
    audit = pd.read_csv(os.path.join(ROOT, "reports", "audit", "signal_audit.csv"), index_col="ecg_id",
                        keep_default_na=False, na_values=["NaN", "nan"])
    X1 = np.load(os.path.join(P1, "X_filtered_mv.npy"), mmap_mode="r")
    sha_x1_before = ecg_audit.file_sha256(os.path.join(P1, "X_filtered_mv.npy"))

    # 1) Aday incelemesi
    review, ref_max, ref_dist = review_candidates(raw, ex1, audit, near, X1, md1, cfg)
    reinst = review.index[review.karar == "reinstated"].tolist()

    # 2) Ek sinyal dosyası (yalnız geri alınanlar)
    sos = pp.design_bandpass(cfg)
    Xs = np.lib.format.open_memmap(os.path.join(P2, "X_supplement_mv.npy"), mode="w+", dtype=cfg.dtype,
                                   shape=(len(reinst), cfg.n_samples, len(cfg.leads)))
    for k, e in enumerate(reinst):
        sig, fields = wfdb.rdsamp(os.path.join(PTBXL, raw.loc[e, "filename_lr"]))
        assert [n.upper() for n in fields["sig_name"]] == cfg.leads
        Xs[k] = pp.bandpass(sig, sos, cfg).astype(cfg.dtype)
    Xs.flush(); del Xs

    # 3) metadata_v2
    pcls = pacing_classes(raw)
    keep_cols = [c for c in md1.columns if c != "row"]
    main = md1[keep_cols].assign(source="main", src_row=md1.row.values)
    sup_src = raw.loc[reinst].copy()
    sup_src["split"] = pp.assign_split(sup_src.strat_fold, cfg)
    sup = pd.DataFrame(index=pd.Index(reinst, name="ecg_id"))
    for c in keep_cols:
        sup[c] = sup_src[c] if c in sup_src.columns else np.nan
    sup["flag_pacemaker"] = sup_src.pacemaker_flag
    sup["flag_plateau_at_extreme"] = audit.loc[reinst, "n_sat_leads"].values > 0
    sup["flag_extreme_amplitude"] = audit.loc[reinst, "n_extreme_leads"].values > 0
    sup["flag_noise_annotation"] = sup_src[["baseline_drift_flag", "static_noise_flag", "burst_noise_flag",
                                            "electrodes_problems_flag"]].any(axis=1)
    sup = sup.assign(source="supplement", src_row=np.arange(len(reinst)))
    md2 = pd.concat([main, sup]).sort_index()
    md2 = md2.join(pcls[["pm_explicit_text", "pm_scp_code", "pacing_class"]])
    md2["reinstated_v2"] = md2.index.isin(reinst)
    md2.insert(0, "idx", np.arange(len(md2)))
    md2.to_csv(os.path.join(P2, "metadata_v2.csv"))

    # 4) exclusion_log_v2: v1'deki tüm dışlamalar + v2 kararı
    ex2 = ex1.copy()
    ex2["v2_decision"] = "excluded"
    ex2["v2_rationale"] = "v1 kararı korundu"
    for e, r in review.iterrows():
        ex2.loc[e, "v2_decision"] = r.karar
        ex2.loc[e, "v2_rationale"] = r.gerekçe
    ex2["pacing_class"] = pcls.reindex(ex2.index).pacing_class
    ex2.to_csv(os.path.join(P2, "exclusion_log_v2.csv"))
    review.to_csv(os.path.join(P2, "technical_review_v2.csv"))

    # 5) bütünlük + manifest
    assert ecg_audit.file_sha256(os.path.join(P1, "X_filtered_mv.npy")) == sha_x1_before
    t1 = _dt.datetime.now()
    info = {
        "created_at": t1.isoformat(timespec="seconds"), "duration_s": round((t1 - t0).total_seconds(), 1),
        "base_version": "v1 (data/processed/*, değiştirilmedi)",
        "X_filtered_mv_sha256_unchanged": True,
        "review_rule": {"R1": "v1 nedeni yalnızca TECH_LIMB_LEAD_INCONSISTENT",
                        "R2": "bağımsız kesin kalite sorunu yok",
                        "R3": f"ham 1-9 s göreli artık <= {cfg.einthoven_max}",
                        "R4": f"filtreli 1-9 s göreli artık <= dahil train maksimumu ({ref_max:.4f}; n={len(ref_dist)})"},
        "reference_distribution_train_filtered_window": {q: float(np.quantile(ref_dist, q)) for q in (0.5, 0.99, 0.999, 1.0)},
        "reinstated": reinst, "kept_excluded": review.index[review.karar != "reinstated"].tolist(),
        "counts": {"records": int(len(md2)), "patients": int(md2.patient_id.nunique()),
                   "excluded": int((ex2.v2_decision == "excluded").sum()),
                   "pacing_class_included": md2.pacing_class.value_counts().to_dict()},
        "pacing_definition": {"definite": "pacemaker metni 'pacemaker' içerir VEYA PACE tanı kodu",
                              "possible": "pacemaker sütunu dolu, belirsiz metin, PACE kodu yok"},
        "preprocess_config": cfg.to_dict(),
    }
    with open(os.path.join(P2, "cohort_v2_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, ensure_ascii=False, default=str)
    files = sorted(f for f in os.listdir(P2) if f.endswith((".npy", ".csv", ".json")) and f != "manifest_v2_sha256.csv")
    pd.DataFrame([(f, os.path.getsize(os.path.join(P2, f)), ecg_audit.file_sha256(os.path.join(P2, f))) for f in files],
                 columns=["file", "bytes", "sha256"]).to_csv(os.path.join(P2, "manifest_v2_sha256.csv"), index=False)
    print(json.dumps({k: info[k] for k in ("reinstated", "kept_excluded", "counts")}, indent=2, ensure_ascii=False))
    return info


if __name__ == "__main__":
    run()
