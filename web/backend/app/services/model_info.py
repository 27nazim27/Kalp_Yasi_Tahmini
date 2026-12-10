"""Model ve araştırma bilgisi. Bu aşamada MODEL YÜKLENMEZ.

Checkpoint dosyaları yalnızca okunup SHA-256 özetleri kilit dosyasındaki değerlerle karşılaştırılır
(reports/final_evaluation_protocol/model_selection_lock.json, salt okunur). Ağırlıklar belleğe
PyTorch ile yüklenmez; tahmin yapılmaz.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.core.config import LOCK_FILE, PROJECT_ROOT
from app.core.research import sha256_file
from app.schemas.api import CheckpointInfo, ModelInfoResponse

E01_RUNS = {
    42: "runs/E01_primary/seed42_20261130_180543",
    123: "runs/E01_primary/seed123_20261130_182507",
    2026: "runs/E01_primary/seed2026_20261130_184117",
}
RUN_FILES = ("best.pt", "config.json", "norm_stats.json")


@lru_cache(maxsize=1)
def _verify_checkpoints(lock_file: Path = LOCK_FILE, root: Path = PROJECT_ROOT) -> tuple[CheckpointInfo, ...]:
    try:
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        expected: dict[str, str] = lock["sha256"]
    except Exception:  # noqa: BLE001
        expected = {}
    out = []
    for seed, run in E01_RUNS.items():
        ok = True
        for name in RUN_FILES:
            rel = f"{run}/{name}"
            path = root / rel
            ok = ok and rel in expected and path.is_file() and sha256_file(path) == expected[rel]
        out.append(CheckpointInfo(seed=seed, run=run, files_verified=ok))
    return tuple(out)


def model_info() -> ModelInfoResponse:
    from app.services.inference import get_ensemble

    checkpoints = list(_verify_checkpoints())
    loaded = get_ensemble(load=False) is not None
    return ModelInfoResponse(
        configuration="E01 Ensemble",
        role_in_research=(
            "İkincil analiz (üç E01 modelinin tahmin ortalaması). Birincil araştırma sonucu, üç modelin "
            "ayrı ayrı hesaplanan metriklerinin ortalamasıdır; bu ikisi farklıdır."
        ),
        architecture="ResNet-1D (4 artık blok, 6 780 385 parametre)",
        seeds=list(E01_RUNS),
        checkpoints=checkpoints,
        checkpoints_verified=all(c.files_verified for c in checkpoints),
        model_loaded=loaded,
        inference_available=loaded,
        note=(
            "Üç checkpoint SHA-256 doğrulamasından sonra CPU'da tam float32 ile çalışır. Fold 9 doğrulaması: hesaplama "
            "doğruluğu ≤ 1e-4 yıl; araştırmanın kayıtlı (GPU TF32) tahminleriyle en büyük fark 0,0175 yıl (sınır 0,02)."
            if loaded
            else "Model yüklenmedi; tahmin yapılamaz."
        ),
        input_contract={
            "format": "WFDB (.hea + .dat), biçim 16",
            "sampling_rate": "100 Hz",
            "samples": "1000 (10 s)",
            "leads": "I, II, III, aVR, aVL, aVF, V1–V6",
            "unit": "mV",
        },
        research_test_results={
            "context": "PTB-XL v1.0.3 fold 10, önceden kilitlenmiş tek değerlendirme (2 150 kayıt, 1 861 hasta)",
            "ensemble_mae": "7,05 yıl [6,81–7,30] — ikincil analiz",
            "primary_mae": "7,31 yıl [7,085–7,556] — birincil sonuç (üç modelin metrik ortalaması)",
        },
    )
