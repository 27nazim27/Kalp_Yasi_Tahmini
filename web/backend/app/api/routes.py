"""API uç noktaları: /health, /model-info, /validate, /predict.

/predict önce WFDB doğrulamasını çalıştırır; doğrulama başarısızsa model çalıştırılmaz. Model yüklü değilse 503 döner;
tahmin hatasında sonuç üretilmez (genel 500). Eğitim veya checkpoint değiştiren uç nokta yoktur.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from app import __version__
from app.core.research import ResearchIntegrityError, ecg_audit
from app.schemas.api import ErrorResponse, HealthResponse, ModelInfoResponse, PredictResponse, ValidationResponse
from app.services.inference import get_ensemble
from app.services.model_info import model_info
from app.services.prediction import validate_and_predict
from app.services.validation import PreparedUpload, UploadedFile, UploadError, prepare_upload, validate_record

router = APIRouter()

ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
    400: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    415: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


def _research_ready() -> bool:
    try:
        ecg_audit()
        return True
    except ResearchIntegrityError:
        return False


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ready = _research_ready()
    model_loaded = get_ensemble(load=False) is not None
    return HealthResponse(
        status="ok" if ready and model_loaded else "degraded",
        service="ekg-yas-analizi-backend",
        version=__version__,
        stage="Aşama 4 — WFDB doğrulaması ve E01 Ensemble tahmini (CPU)",
        validation_available=ready,
        model_loaded=model_loaded,
        inference_available=ready and model_loaded,
    )


@router.get("/model-info", response_model=ModelInfoResponse)
async def get_model_info() -> ModelInfoResponse:
    return await run_in_threadpool(model_info)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content=ErrorResponse.model_validate({"error": {"code": code, "message": message}}).model_dump()
    )


async def _read_upload(request: Request) -> PreparedUpload | JSONResponse:
    settings = request.app.state.settings
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        return _error(415, "unsupported_media_type", "İstek multipart/form-data biçiminde olmalıdır.")
    try:
        form = await request.form(max_files=3, max_fields=0, max_part_size=settings.max_request_bytes)
    except Exception:  # noqa: BLE001 — bozuk multipart gövdesi
        return _error(400, "bad_request", "Yükleme okunamadı.")
    try:
        files: list[UploadedFile] = []
        for key, value in form.multi_items():
            if key != "files" or not isinstance(value, UploadFile):
                return _error(400, "bad_request", "Beklenmeyen form alanı.")
            files.append(UploadedFile(filename=value.filename or "", data=await value.read()))
        return prepare_upload(files, settings)
    except UploadError as exc:
        return _error(exc.status, exc.code, exc.message)
    finally:
        await form.close()


@router.post("/validate", response_model=ValidationResponse, responses=ERROR_RESPONSES)
async def validate(request: Request) -> ValidationResponse | JSONResponse:
    """WFDB .hea + .dat çiftini doğrular. Tahmin üretmez; dosya saklamaz."""
    if not _research_ready():
        return _error(503, "service_unavailable", "Doğrulama servisi şu anda hazır değil.")
    upload = await _read_upload(request)
    if isinstance(upload, JSONResponse):
        return upload
    return await run_in_threadpool(validate_record, upload, request.app.state.settings)


@router.post("/predict", response_model=PredictResponse, responses=ERROR_RESPONSES)
async def predict(request: Request) -> PredictResponse | JSONResponse:
    """Doğrulama + E01 Ensemble tahmini (CPU). Doğrulama başarısızsa `prediction` boştur ve model çalıştırılmaz."""
    if not _research_ready():
        return _error(503, "service_unavailable", "Doğrulama servisi şu anda hazır değil.")
    ensemble = get_ensemble(load=False)
    if ensemble is None:
        return _error(503, "model_unavailable", "Model yüklenmedi; tahmin şu anda yapılamıyor.")
    upload = await _read_upload(request)
    if isinstance(upload, JSONResponse):
        return upload
    return await run_in_threadpool(validate_and_predict, upload, request.app.state.settings, ensemble)
