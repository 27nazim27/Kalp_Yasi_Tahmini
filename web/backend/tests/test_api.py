"""Uç noktalar ve araştırma kodu bütünlüğü."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.research import ResearchIntegrityError, load_research_module, sha256_file


def test_health_reports_real_model_state(client, monkeypatch):
    import app.api.routes as routes

    monkeypatch.setattr(routes, "get_ensemble", lambda load=False: None)
    body = client.get("/health").json()
    assert body["validation_available"] is True
    assert body["model_loaded"] is False and body["inference_available"] is False
    assert body["status"] == "degraded"


def test_model_info(client):
    from app.services.inference import get_ensemble

    assert get_ensemble() is not None
    body = client.get("/model-info").json()
    assert body["configuration"] == "E01 Ensemble"
    assert body["model_loaded"] is True and body["inference_available"] is True and body["device"] == "cpu"
    assert body["seeds"] == [42, 123, 2026]
    assert "İkincil" in body["role_in_research"]
    # Checkpoint dosyaları kilit dosyasındaki özetlerle eşleşir (yüklenmeden, yalnız okunarak).
    assert body["checkpoints_verified"] is True


def test_unknown_route_generic_404(client):
    r = client.get("/olmayan-yol")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "http_error"


def test_research_module_hash_mismatch_refuses_import(tmp_path: Path):
    mod = tmp_path / "fake.py"
    mod.write_text("X = 1\n", encoding="utf-8")
    with pytest.raises(ResearchIntegrityError):
        load_research_module("fake.py", src_dir=tmp_path, expected="0" * 64)


def test_research_module_loads_without_bytecode(tmp_path: Path):
    mod = tmp_path / "fake.py"
    mod.write_text("X = 41 + 1\n", encoding="utf-8")
    m = load_research_module("fake.py", src_dir=tmp_path, expected=sha256_file(mod))
    assert m.X == 42
    assert not (tmp_path / "__pycache__").exists()


def test_research_audit_module_verified():
    from app.core.research import research_status

    status = research_status()
    assert status == {"ecg_audit.py": True, "preprocess.py": True, "data.py": True, "models.py": True}
