"""Fold 9 doğrulaması — iki katmanlı ölçüt (kullanıcı kararı, 2026-12-02).

A. HESAPLAMA DOĞRULUĞU (≤ 1e-4 yıl)
   Web tahmin katmanının CPU float32 çıktısı, AYNI girdi üzerindeki tam float32 referans hesapla karşılaştırılır:
   * birincil referans: GPU, TF32 KAPALI (cudnn.allow_tf32 = cuda.matmul.allow_tf32 = False) — CUDA varsa
   * ek referans    : CPU float64 (her ortamda)
   GPU yalnızca bu referans hesabı için kullanılır; uygulama CPU'da çalışır.

B. TARİHSEL TAHMİN UYUMU (≤ 0,02 yıl)
   CPU tahminleri, araştırmanın kayıtlı fold 9 tahminleriyle (val_predictions.csv) karşılaştırılır. Kayıtlı tahminler
   eğitim sırasında GPU'da cuDNN TF32 açıkken ve 256'lık gruplarla üretilmiştir; fark bu tarihsel sayısal yoldan
   kaynaklanır. Bu ölçüt BİREBİR EŞDEĞERLİK DEĞİLDİR.

Koruma: yalnızca fold 9. Kayıt listesi run'ların val_predictions.csv dosyalarından gelir; her kaydın strat_fold değeri
9 olarak doğrulanır, aksi hâlde betik durur. FOLD 10 KULLANILMAZ. Yaş, MAE veya başarım metriği hesaplanmaz.
Araştırma dosyaları yalnızca okunur. Çıktı: web/backend/verification/fold9_equivalence.json

Kullanım:  .venv\\Scripts\\python scripts\\verify_fold9_equivalence.py [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.core.research import data as research_data  # noqa: E402
from app.services.inference import E01_RUNS, EnsembleE01  # noqa: E402

TOL_COMPUTE = 1e-4  # A
TOL_HISTORICAL = 0.02  # B
PTBXL = PROJECT_ROOT / "data" / "ptbxl"


def recorded_predictions() -> dict[int, dict[int, float]]:
    """{seed: {ecg_id: kayıtlı tahmin}} — yalnız 'ecg_id' ve 'pred' sütunları kullanılır."""
    out: dict[int, dict[int, float]] = {}
    for seed, run in E01_RUNS.items():
        with (PROJECT_ROOT / run / "val_predictions.csv").open(encoding="utf-8") as fh:
            out[seed] = {int(r["ecg_id"]): float(r["pred"]) for r in csv.DictReader(fh)}
    return out


def fold9_paths(ecg_ids: set[int]) -> dict[int, Path]:
    """Yalnız istenen kayıtlar için strat_fold == 9 doğrulanır; diğer satırlar kullanılmaz."""
    paths: dict[int, Path] = {}
    with (PTBXL / "ptbxl_database.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eid = int(row["ecg_id"])
            if eid not in ecg_ids:
                continue
            if int(float(row["strat_fold"])) != 9:
                raise SystemExit(f"DURDURULDU: ecg_id {eid} fold 9 değil")
            paths[eid] = PTBXL / row["filename_lr"]
    if set(paths) != ecg_ids:
        raise SystemExit("DURDURULDU: bazı kayıtlar metadata'da bulunamadı")
    return paths


def fold9_ids(limit: int = 0) -> list[int]:
    rec = recorded_predictions()
    sets = [set(v) for v in rec.values()]
    if not all(s == sets[0] for s in sets):
        raise SystemExit("DURDURULDU: run'ların doğrulama kümeleri aynı değil")
    ids = sorted(sets[0])
    return ids[:: max(1, len(ids) // limit)][:limit] if limit else ids


def reference_outputs(
    ens: EnsembleE01, inputs: npt.NDArray[np.float32], device: str, dtype: str
) -> dict[int, npt.NDArray[np.float64]]:
    """Aynı (kırpılmış, float32) girdiler üzerinde referans hesap. Modellerin kopyası kullanılır; web modelleri değişmez."""
    import copy

    import torch

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    data = research_data()
    out: dict[int, npt.NDArray[np.float64]] = {}
    for mem in ens.members:
        model = copy.deepcopy(mem.model).to(device)
        model = model.double() if dtype == "float64" else model
        xn = data.normalize(inputs, mem.normalization, mem.stats)
        t = torch.from_numpy(np.ascontiguousarray(xn.transpose(0, 2, 1)))
        t = t.double() if dtype == "float64" else t
        preds = []
        with torch.no_grad():
            for k in range(0, len(t), 128):
                preds.append(model(t[k : k + 128].to(device)).double().cpu().numpy())
        out[mem.seed] = np.concatenate(preds)
        del model
    return out


def run(limit: int = 0) -> dict[str, object]:
    import torch

    rec = recorded_predictions()
    ids = fold9_ids(limit)
    paths = fold9_paths(set(ids))

    t0 = time.time()
    ens = EnsembleE01.load()
    load_s = time.time() - t0

    web: dict[int, list[float]] = {s: [] for s in E01_RUNS}
    web_ens: list[float] = []
    inputs: list[npt.NDArray[np.float32]] = []
    t1 = time.time()
    for eid in ids:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sig, _ = wfdb.rdsamp(str(paths[eid]))
        sig = np.asarray(sig, dtype=np.float64)
        p = ens.predict(sig)
        for seed, value in p.members:
            web[seed].append(value)
        web_ens.append(p.ensemble_years)
        inputs.append(ens.preprocess(sig))
    infer_s = time.time() - t1
    x = np.stack(inputs)

    # --- A: hesaplama doğruluğu
    refs: dict[str, dict[int, npt.NDArray[np.float64]]] = {"cpu_float64": reference_outputs(ens, x, "cpu", "float64")}
    if torch.cuda.is_available():
        refs["gpu_float32_tf32_off"] = reference_outputs(ens, x, "cuda", "float32")
    a_results = {
        name: {str(s): float(np.max(np.abs(np.asarray(web[s]) - ref[s]))) for s in E01_RUNS} for name, ref in refs.items()
    }
    a_primary = "gpu_float32_tf32_off" if "gpu_float32_tf32_off" in a_results else "cpu_float64"
    a_pass = all(v <= TOL_COMPUTE for res in a_results.values() for v in res.values())

    # --- B: tarihsel uyum
    b_per_seed = {}
    for s in E01_RUNS:
        d = np.abs(np.asarray(web[s]) - np.asarray([rec[s][i] for i in ids]))
        b_per_seed[str(s)] = {"max_abs_diff": float(d.max()), "n_over_1e-3": int((d > 1e-3).sum()), "n": len(d)}
    ens_rec = np.mean([[rec[s][i] for i in ids] for s in E01_RUNS], axis=0)
    b_ensemble = float(np.max(np.abs(np.asarray(web_ens) - ens_rec)))
    b_pass = all(v["max_abs_diff"] <= TOL_HISTORICAL for v in b_per_seed.values()) and b_ensemble <= TOL_HISTORICAL

    return {
        "fold": 9,
        "fold10_used": False,
        "n_records": len(ids),
        "device_web_inference": "cpu (float32)",
        "A_computational_accuracy": {
            "tolerance_years": TOL_COMPUTE,
            "primary_reference": a_primary,
            "max_abs_diff_years": a_results,
            "passed": a_pass,
        },
        "B_historical_agreement": {
            "tolerance_years": TOL_HISTORICAL,
            "per_seed": b_per_seed,
            "ensemble_vs_mean_of_recorded_max_abs_diff": b_ensemble,
            "passed": b_pass,
            "interpretation": (
                "Birebir eşdeğerlik değildir. Kayıtlı tahminler eğitim sırasında GPU'da cuDNN TF32 açıkken ve 256'lık "
                "gruplarla üretilmiştir; fark bu tarihsel sayısal yoldan kaynaklanır. Web ön işlemesinin girdisi araştırma "
                "verisiyle bit düzeyinde aynıdır."
            ),
        },
        "passed": a_pass and b_pass,
        "performance_cpu": {
            "model_load_s": round(load_s, 2),
            "records": len(ids),
            "total_s": round(infer_s, 2),
            "per_record_ms_incl_read_filter_3_models": round(1000 * infer_s / len(ids), 1),
            "torch_threads": torch.get_num_threads(),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    summary = run(args.limit)
    out = Path(__file__).resolve().parents[1] / "verification" / "fold9_equivalence.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
