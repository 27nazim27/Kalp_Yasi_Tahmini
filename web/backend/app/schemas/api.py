"""API yanıt şemaları. Hiçbir şema tahmin, güven skoru veya klinik değerlendirme alanı içermez."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CheckStatus = Literal["pass", "fail", "warn", "skip"]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class ValidationCheck(BaseModel):
    id: str
    label: str
    status: CheckStatus
    detail: str
    source: str = Field(description="Kuralın dayanağı (araştırma kodu veya güvenlik kuralı)")


class RecordSummary(BaseModel):
    record_name: str | None = None
    fs_hz: float | None = None
    n_samples: int | None = None
    duration_s: float | None = None
    n_leads: int | None = None
    leads: list[str] | None = None
    units: list[str] | None = None
    fmt: list[str] | None = None


class ValidationResponse(BaseModel):
    valid: bool = Field(description="Kayıt, araştırmanın veri sözleşmesine uygun mu (yalnız doğrulama)")
    message: str
    record: RecordSummary
    checks: list[ValidationCheck]
    prediction_performed: Literal[False] = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    stage: str
    validation_available: bool
    model_loaded: bool
    inference_available: bool


class MemberPrediction(BaseModel):
    seed: int
    predicted_age_years: float
    checkpoint_sha256_prefix: str


class Prediction(BaseModel):
    """E01 Ensemble tahmini. Güven skoru, kişiye özel aralık, risk veya tanı alanı YOKTUR (bilinçli)."""

    configuration: Literal["E01 Ensemble"] = "E01 Ensemble"
    analysis_role: str
    predicted_age_years: float = Field(description="Üç E01 modelinin tahminlerinin aritmetik ortalaması")
    members: list[MemberPrediction]
    within_training_age_range: bool = Field(description="Tahmin, eğitim verisinin yaş aralığında (18–89) mı")
    model_version: str
    device: Literal["cpu"] = "cpu"
    population_error_note: str
    numerical_note: str


class SignalData(BaseModel):
    """Yüklenen kaydın ham sinyali (araştırmanın okuma yoluyla, mV). Model girdisi 1–9 s penceresidir."""

    fs_hz: float
    units: Literal["mV"] = "mV"
    leads: list[str]
    samples: list[list[float]] = Field(description="Derivasyon başına 1000 örnek")
    model_window_s: tuple[float, float] = (1.0, 9.0)


class PredictResponse(BaseModel):
    validation: ValidationResponse
    prediction_performed: bool
    prediction: Prediction | None
    signal: SignalData | None


class CheckpointInfo(BaseModel):
    seed: int
    run: str
    files_verified: bool


class ModelInfoResponse(BaseModel):
    configuration: str
    role_in_research: str
    architecture: str
    seeds: list[int]
    checkpoints: list[CheckpointInfo]
    checkpoints_verified: bool
    model_loaded: bool
    inference_available: bool
    device: Literal["cpu"] = "cpu"
    note: str
    input_contract: dict[str, str]
    research_test_results: dict[str, str]
