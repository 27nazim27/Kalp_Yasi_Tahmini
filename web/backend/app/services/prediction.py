"""Doğrulama + E01 Ensemble tahmini. Doğrulama başarısızsa model çalıştırılmaz.

Bu modül tahmin değerini değiştirmez, yuvarlamaz veya düzeltmez; kalibrasyon yoktur. Kişiye özel güven skoru,
güven aralığı, risk veya klinik yorum üretilmez.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from app.core.config import EXPECTED_FS, Settings
from app.schemas.api import MemberPrediction, Prediction, PredictResponse, SignalData
from app.services.inference import EnsembleE01
from app.services.validation import DISPLAY_LEAD, PreparedUpload, validate_with_signal

TRAINING_AGE_RANGE = (18.0, 89.0)
ANALYSIS_ROLE = (
    "İkincil analiz: üç E01 modelinin (tohum 42, 123, 2026) tahminlerinin aritmetik ortalaması. Araştırmanın "
    "birincil sonucu, üç modelin ayrı ayrı hesaplanan metriklerinin ortalamasıdır; ikisi farklı kavramlardır."
)
POPULATION_ERROR_NOTE = (
    "Araştırmanın kilitli test kümesinde (PTB-XL fold 10, 2 150 kayıt) E01 Ensemble için ortalama mutlak hata "
    "7,05 yıldır. Bu, popülasyon düzeyinde bir ortalamadır; bu kayıt için bir güven aralığı veya hata payı değildir."
)
NUMERICAL_NOTE = (
    "Tahmin CPU'da tam float32 ile hesaplanır. Araştırmadaki kayıtlı tahminler GPU'da TF32 ile üretildiğinden, aynı "
    "kayıt için en fazla yaklaşık 0,02 yıllık sayısal fark olabilir (fold 9 doğrulaması: en büyük fark 0,0175 yıl)."
)
LEAD_ORDER = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


def _signal_payload(sig: npt.NDArray[np.float64]) -> SignalData:
    # WFDB biçim 16, kazanç 1000/mV: çözünürlük 0,001 mV. Üç ondalık basamak bilgi kaybı yaratmaz.
    samples = [np.round(sig[:, j], 3).tolist() for j in range(sig.shape[1])]
    return SignalData(fs_hz=EXPECTED_FS, leads=[DISPLAY_LEAD.get(n, n) for n in LEAD_ORDER], samples=samples)


def validate_and_predict(upload: PreparedUpload, settings: Settings, ensemble: EnsembleE01) -> PredictResponse:
    validation, sig = validate_with_signal(upload, settings)
    if not validation.valid or sig is None:
        return PredictResponse(validation=validation, prediction_performed=False, prediction=None, signal=None)

    out = ensemble.predict(sig)  # hata -> InferenceError; çağıran 500 döndürür, sonuç üretilmez
    members = {m.seed: m for m in ensemble.members}
    lo, hi = TRAINING_AGE_RANGE
    prediction = Prediction(
        analysis_role=ANALYSIS_ROLE,
        predicted_age_years=out.ensemble_years,
        members=[
            MemberPrediction(seed=s, predicted_age_years=v, checkpoint_sha256_prefix=members[s].checkpoint_sha256[:12])
            for s, v in out.members
        ],
        within_training_age_range=lo <= out.ensemble_years <= hi,
        model_version="E01 (ResNet-1D) · 3 checkpoint · PTB-XL v1.0.3 · kilit rev. 3",
        population_error_note=POPULATION_ERROR_NOTE,
        numerical_note=NUMERICAL_NOTE,
    )
    return PredictResponse(validation=validation, prediction_performed=True, prediction=prediction, signal=_signal_payload(sig))
