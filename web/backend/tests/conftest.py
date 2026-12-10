from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import load_settings
from app.main import create_app
from tests.wfdb_factory import write_record


@pytest.fixture
def work_dir(tmp_path: Path) -> Path:
    """Uygulamanın geçici dizinleri yalnız bu klasörde oluşturulur; testler sonradan boş olduğunu denetler."""
    d = tmp_path / "work"
    d.mkdir()
    return d


@pytest.fixture
def client(work_dir: Path) -> TestClient:
    settings = replace(load_settings(), temp_root=work_dir)
    return TestClient(create_app(settings), raise_server_exceptions=False)


@pytest.fixture
def record_dir(tmp_path: Path) -> Path:
    return tmp_path / "records"


@pytest.fixture
def valid_record(record_dir: Path) -> tuple[bytes, bytes]:
    return write_record(record_dir)


def upload(client: TestClient, files: list[tuple[str, bytes]], path: str = "/validate"):
    return client.post(path, files=[("files", (name, data, "application/octet-stream")) for name, data in files])


def check_status(body: dict, check_id: str) -> str:
    return next(c["status"] for c in body["checks"] if c["id"] == check_id)
