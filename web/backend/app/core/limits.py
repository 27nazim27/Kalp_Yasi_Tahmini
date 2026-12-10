"""İstek gövdesi boyut sınırı (saf ASGI ara katmanı).

Hem ``Content-Length`` başlığını hem de gerçekte okunan bayt sayısını denetler; böylece başlığı
olmayan (chunked) veya yanlış başlık bildiren istekler de sınırı aşamaz. Sınır aşılınca 413 döner ve
gövdenin geri kalanı uygulamaya iletilmez.
"""

from __future__ import annotations

import json
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send


class _BodyTooLarge(Exception):
    pass


def _error_body(code: str, message: str) -> bytes:
    return json.dumps({"error": {"code": code, "message": message}}, ensure_ascii=False).encode("utf-8")


async def _send_json(send: Send, status: int, body: bytes) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json; charset=utf-8"), (b"cache-control", b"no-store")],
        }
    )
    await send({"type": "http.response.body", "body": body})


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        too_large = _error_body("payload_too_large", "Yükleme boyutu sınırı (1 MB) aşıldı.")
        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    await _send_json(send, 400, _error_body("bad_request", "Geçersiz istek."))
                    return
                if declared > self.max_bytes:
                    await _send_json(send, 413, too_large)
                    return

        received = 0
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if not response_started:
                await _send_json(send, 413, too_large)


def security_headers() -> list[tuple[str, Any]]:
    """Tüm yanıtlara eklenen başlıklar: içerik türü tahmini kapalı, önbelleğe alma yok."""
    return [
        ("X-Content-Type-Options", "nosniff"),
        ("Cache-Control", "no-store"),
        ("Referrer-Policy", "no-referrer"),
    ]
