"""/predict uç noktası ve E01 Ensemble yükleme kuralları. Fold 10 kullanılmaz."""

from __future__ import annotations

import json
import shutil
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import wfdb
from fastapi.testclient import TestClient

import app.api.routes as routes
from app.core.config import PROJECT_ROOT, load_settings
from app.main import create_app
from app.services.inference import E01_RUNS, EnsembleE01, InferenceError, ModelLoadError, get_ensemble
from tests.conftest import upload as _upload
from tests.wfdb_factory import write_record


def upload(client, files):
    return _upload(client, files, path="/predict")


REAL = PROJECT_ROOT / "data" / "ptbxl" / "records100" / "00000" / "00001_lr"  # ecg_id 1, fold 3 (eğitim fold'u)


@pytest.fixture(scope="module")
def ensemble() -> EnsembleE01:
    ens = get_ensemble()
    assert ens is not None
    return ens


@pytest.fixture
def live(work_dir: Path):
    """Lifespan çalışır: model açılışta yüklenir."""
    with TestClient(create_app(replace(load_settings(), temp_root=work_dir)), raise_server_exceptions=False) as c:
        yield c


def _real_files() -> list[tuple[str, bytes]]:
    return [("00001_lr.hea", REAL.with_suffix(".hea").read_bytes()), ("00001_lr.dat", REAL.with_suffix(".dat").read_bytes())]


def test_health_after_startup(live):
    body = live.get("/health").json()
    assert body == body | {"status": "ok", "model_loaded": True, "inference_available": True}


def test_predict_real_record(live, ensemble, work_dir):
    r = upload(live, _real_files())
    assert r.status_code == 200
    body = r.json()
    assert body["validation"]["valid"] is True and body["prediction_performed"] is True
    p = body["prediction"]
    assert p["configuration"] == "E01 Ensemble" and p["device"] == "cpu"
    assert p["analysis_role"].startswith("İkincil analiz")
    assert [m["seed"] for m in p["members"]] == [42, 123, 2026]
    member_values = [m["predicted_age_years"] for m in p["members"]]
    assert all(np.isfinite(member_values))
    assert p["predicted_age_years"] == pytest.approx(float(np.mean(member_values)), abs=1e-9)
    assert p["within_training_age_range"] == (18 <= p["predicted_age_years"] <= 89)
    assert "popülasyon düzeyinde" in p["population_error_note"]

    # Uç nokta, araştırmanın okuma yoluyla doğrudan çalıştırılan katmanla aynı sonucu verir.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sig, _ = wfdb.rdsamp(str(REAL))
    direct = ensemble.predict(np.asarray(sig, dtype=np.float64))
    assert p["predicted_age_years"] == pytest.approx(direct.ensemble_years, abs=1e-9)

    s = body["signal"]
    assert s["fs_hz"] == 100.0 and s["units"] == "mV" and s["model_window_s"] == [1.0, 9.0]
    assert s["leads"] == ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    assert len(s["samples"]) == 12 and all(len(lead) == 1000 for lead in s["samples"])
    assert np.allclose(np.asarray(s["samples"]).T, sig, atol=5e-4)
    assert list(work_dir.iterdir()) == []


def test_no_confidence_risk_or_interval_fields(live):
    text = json.dumps(upload(live, _real_files()).json(), ensure_ascii=False).lower()
    for forbidden in ("confidence", "güven skoru", "risk_score", "interval", "heart_age", "diagnos", "kalp yaşı"):
        assert forbidden not in text


def test_invalid_record_is_not_predicted(live, record_dir, monkeypatch):
    calls = []
    monkeypatch.setattr(EnsembleE01, "predict", lambda self, sig: calls.append(1))
    hea, dat = write_record(record_dir, fs=500)
    body = upload(live, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["validation"]["valid"] is False
    assert body["prediction_performed"] is False and body["prediction"] is None and body["signal"] is None
    assert calls == []


def test_model_unavailable_returns_503(client, monkeypatch):
    monkeypatch.setattr(routes, "get_ensemble", lambda load=False: None)
    r = upload(client, _real_files())
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"


def test_inference_failure_returns_no_result(live, monkeypatch, work_dir):
    def boom(self, sig):
        raise InferenceError("model çıktısı geçersiz")

    monkeypatch.setattr(EnsembleE01, "predict", boom)
    r = upload(live, _real_files())
    assert r.status_code == 500
    assert r.json() == {"error": {"code": "internal_error", "message": "Beklenmeyen bir hata oluştu."}}
    assert "predicted_age" not in r.text
    assert list(work_dir.iterdir()) == []


def test_upload_errors_still_apply_to_predict(live):
    r = upload(live, [("00001_lr.hea", REAL.with_suffix(".hea").read_bytes())])
    assert r.status_code == 400 and r.json()["error"]["code"] == "missing_data"


def test_models_run_on_cpu_in_eval_mode(ensemble):
    assert len(ensemble.members) == 3
    for m in ensemble.members:
        assert m.model.training is False
        assert {p.device.type for p in m.model.parameters()} == {"cpu"}
        assert m.window == "crop8s" and m.normalization == "per_lead_dataset"


def test_preprocess_config_matches_recorded_research_config(ensemble):
    """Web katmanının kullandığı filtre ayarları, araştırmanın v2 kohortunda kaydedilen ayarlarla aynıdır."""
    recorded = json.loads((PROJECT_ROOT / "data" / "processed" / "v2" / "cohort_v2_info.json").read_text(encoding="utf-8"))
    rc = recorded["preprocess_config"]
    cfg = ensemble._cfg
    for key in ("fs", "n_samples", "bp_low_hz", "bp_high_hz", "bp_order", "pad_type", "pad_len_s", "dtype"):
        assert getattr(cfg, key) == rc[key], key
    assert list(cfg.leads) == rc["leads"]


def _copy_run(tmp: Path, seed: int) -> Path:
    run = E01_RUNS[seed]
    dst = tmp / run
    dst.mkdir(parents=True)
    for name in ("best.pt", "config.json", "norm_stats.json"):
        shutil.copy2(PROJECT_ROOT / run / name, dst / name)
    return dst


def _lock(tmp: Path, entries: dict[str, str]) -> Path:
    p = tmp / "lock.json"
    p.write_text(json.dumps({"sha256": entries}), encoding="utf-8")
    return p


def test_checkpoint_hash_mismatch_refuses_load(tmp_path):
    import hashlib

    run = E01_RUNS[42]
    _copy_run(tmp_path, 42)
    entries = {
        f"{run}/{n}": hashlib.sha256((tmp_path / run / n).read_bytes()).hexdigest() for n in ("config.json", "norm_stats.json")
    }
    entries[f"{run}/best.pt"] = "0" * 64
    with pytest.raises(ModelLoadError):
        EnsembleE01.load(root=tmp_path, lock_file=_lock(tmp_path, entries), runs={42: run})


def test_config_mismatch_refuses_load(tmp_path):
    import hashlib

    run = E01_RUNS[42]
    dst = _copy_run(tmp_path, 42)
    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    cfg["data"]["window"] = "full"
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    entries = {
        f"{run}/{n}": hashlib.sha256((dst / n).read_bytes()).hexdigest() for n in ("best.pt", "config.json", "norm_stats.json")
    }
    with pytest.raises(ModelLoadError):
        EnsembleE01.load(root=tmp_path, lock_file=_lock(tmp_path, entries), runs={42: run})
