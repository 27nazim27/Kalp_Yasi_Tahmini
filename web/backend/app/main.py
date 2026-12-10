"""FastAPI uygulaması.

Çalıştırma (web/backend klasöründe):
    .venv\\Scripts\\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Yalnızca yerel ağ arayüzünde dinlenmesi önerilir. Uygulama hiçbir harici servise bağlanmaz.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import __version__
from app.api.routes import router
from app.core.config import Settings, load_settings
from app.core.limits import BodySizeLimitMiddleware, security_headers
from app.services.inference import get_ensemble

log = logging.getLogger("ekg")


class SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.headers = [(k.lower().encode(), v.encode()) for k, v in security_headers()]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                existing = {k for k, _ in message.get("headers", [])}
                message["headers"] = list(message.get("headers", [])) + [h for h in self.headers if h[0] not in existing]
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        # Model bir kez, açılışta yüklenir (SHA-256 doğrulamalı, CPU). Başarısızsa servis "model yok" bildirir.
        if settings.load_model:
            await run_in_threadpool(get_ensemble)
        yield

    app = FastAPI(
        title="EKG Yaş Analizi — Backend",
        version=__version__,
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.include_router(router)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        messages = {404: "Kaynak bulunamadı.", 405: "Bu yöntem desteklenmiyor."}
        return _err(exc.status_code, "http_error", messages.get(exc.status_code, "İstek işlenemedi."))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
        return _err(422, "invalid_request", "İstek geçersiz.")

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Ayrıntı yalnız sunucu günlüğüne; dosya içeriği günlüğe yazılmaz.
        log.error("Beklenmeyen hata: %s", type(exc).__name__)
        return _err(500, "internal_error", "Beklenmeyen bir hata oluştu.")

    # Ara katman sırası: en son eklenen en dışta çalışır.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
        max_age=600,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    return app


app = create_app()
