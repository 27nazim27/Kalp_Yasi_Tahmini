"""Güvenlik: boyut sınırı, yol geçişi, geçici dosyaların silinmesi, hata sızıntısı, CORS."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

import app.services.validation as validation
from app.core.limits import BodySizeLimitMiddleware
from tests.conftest import check_status, upload
from tests.wfdb_factory import write_record


def test_upload_over_1mb_rejected(client, valid_record, work_dir):
    hea, _ = valid_record
    r = upload(client, [("rec01.hea", hea), ("rec01.dat", b"\x00" * 1_100_000)])
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "payload_too_large"
    assert list(work_dir.iterdir()) == []


def test_body_limit_without_content_length():
    """Content-Length bildirmeyen (chunked) gövde de sayılarak sınırlanır."""
    reached_app = {"read": 0}

    async def inner_app(scope, receive, send):
        while True:
            msg = await receive()
            reached_app["read"] += len(msg.get("body", b""))
            if not msg.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    chunks = [b"x" * 400_000] * 4
    messages = [{"type": "http.request", "body": c, "more_body": i < len(chunks) - 1} for i, c in enumerate(chunks)]
    sent: list[dict] = []

    async def receive():
        return messages.pop(0)

    async def send(msg):
        sent.append(msg)

    mw = BodySizeLimitMiddleware(inner_app, max_bytes=1_000_000)
    asyncio.run(mw({"type": "http", "headers": []}, receive, send))
    assert sent[0]["status"] == 413
    assert reached_app["read"] <= 1_000_000


@pytest.mark.parametrize(
    "bad_name",
    [
        "../rec01.hea",
        "..\\rec01.hea",
        "/etc/rec01.hea",
        "rec01.hea.exe",
        "rec 01.hea",
        ".hea",
        "rec01.HEA\x00.dat",
        "a" * 90 + ".hea",
    ],
)
def test_path_traversal_and_bad_names_rejected(client, valid_record, bad_name, tmp_path):
    hea, dat = valid_record
    before = sorted(p.name for p in tmp_path.iterdir())
    r = upload(client, [(bad_name, hea), ("rec01.dat", dat)])
    assert r.status_code == 400
    assert r.json()["error"]["code"] in ("invalid_filename", "missing_header", "bad_request")
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_windows_absolute_path_reduced_to_basename_by_parser(client, valid_record, work_dir, tmp_path):
    """python-multipart, 'C:\\...\\ad.hea' biçimindeki adları son bileşene indirir; yol bilgisi uygulamaya ulaşmaz.
    İstemci adı hiçbir zaman dosya yolu olarak kullanılmadığından sonuç yalnız <kayıt>.hea olarak işlenir."""
    hea, dat = valid_record
    before = sorted(p.name for p in tmp_path.iterdir())
    r = upload(client, [("C:\\temp\\rec01.hea", hea), ("rec01.dat", dat)])
    assert r.status_code in (200, 400)
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not Path("C:/temp/rec01.hea").exists() or Path("C:/temp/rec01.hea").stat().st_size != len(hea)
    assert list(work_dir.iterdir()) == []


def test_header_referencing_parent_path(client, valid_record, work_dir, tmp_path):
    """Başlık içinde '../' ile dışarıdaki bir veri dosyasına başvurulamaz: kayıt reddedilir, sinyal okunmaz."""
    hea, dat = valid_record
    evil = hea.replace(b"rec01.dat", b"../rec01.dat")
    body = upload(client, [("rec01.hea", evil), ("rec01.dat", dat)]).json()
    assert body["valid"] is False
    assert "fail" in (check_status(body, "header"), check_status(body, "data_file"))
    assert check_status(body, "readable") == "skip"
    assert not (tmp_path / "rec01.dat").exists()
    assert list(work_dir.iterdir()) == []


def test_temp_files_removed_on_success_failure_and_crash(client, record_dir, work_dir, monkeypatch):
    hea, dat = write_record(record_dir)
    assert upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()["valid"] is True
    assert list(work_dir.iterdir()) == []

    assert upload(client, [("rec01.hea", hea), ("rec01.dat", dat[:-10])]).json()["valid"] is False
    assert list(work_dir.iterdir()) == []

    def boom(*_args, **_kwargs):
        raise RuntimeError("C:\\gizli\\yol sızmamalı")

    monkeypatch.setattr(validation, "_signal_checks", boom)
    r = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)])
    assert r.status_code == 500
    assert list(work_dir.iterdir()) == []


def test_internal_errors_not_leaked(client, valid_record, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("C:\\gizli\\yol\\secret-token")

    monkeypatch.setattr(validation, "_signal_checks", boom)
    hea, dat = valid_record
    r = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)])
    assert r.status_code == 500
    assert r.json() == {"error": {"code": "internal_error", "message": "Beklenmeyen bir hata oluştu."}}
    assert "secret" not in r.text and "gizli" not in r.text and "Traceback" not in r.text


def test_non_multipart_rejected(client):
    r = client.post("/validate", content=b"{}", headers={"content-type": "application/json"})
    assert r.status_code == 415


def test_unexpected_form_field_rejected(client, valid_record):
    hea, dat = valid_record
    r = client.post("/validate", files=[("files", ("rec01.hea", hea)), ("other", ("rec01.dat", dat))])
    assert r.status_code == 400


def test_cors_allows_only_dev_frontend(client):
    ok = client.options("/validate", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.options("/validate", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers
    simple = client.get("/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_security_headers_present(client):
    r = client.get("/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"


def test_docs_disabled_by_default(client):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_no_training_or_checkpoint_endpoints(client):
    routes = {getattr(r, "path", "") for r in client.app.routes}
    api = {p for p in routes if not p.startswith(("/docs", "/openapi", "/redoc"))}
    assert api == {"/health", "/model-info", "/validate", "/predict"}
    assert not any(k in p for p in routes for k in ("train", "checkpoint", "upload-model", "weights"))


def test_temp_dirs_are_random(work_dir: Path, valid_record, monkeypatch):
    seen: list[str] = []
    real_mkdtemp = validation.tempfile.mkdtemp

    def spy(*args, **kwargs):
        p = real_mkdtemp(*args, **kwargs)
        seen.append(Path(p).name)
        return p

    monkeypatch.setattr(validation.tempfile, "mkdtemp", spy)
    from dataclasses import replace

    from app.core.config import load_settings

    settings = replace(load_settings(), temp_root=work_dir)
    up = validation.PreparedUpload(stem="rec01", header=valid_record[0], data=valid_record[1])
    validation.validate_record(up, settings)
    validation.validate_record(up, settings)
    assert len(set(seen)) == 2 and all(s.startswith("ekg-") and len(s) > 8 for s in seen)
    assert list(work_dir.iterdir()) == []
