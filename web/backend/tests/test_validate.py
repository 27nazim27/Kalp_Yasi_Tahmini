"""WFDB doğrulama senaryoları (API üzerinden)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from app.core.config import PROJECT_ROOT
from tests.conftest import check_status, upload
from tests.wfdb_factory import LEADS, synthetic_signal, write_record


def test_valid_synthetic_record(client, valid_record, work_dir):
    hea, dat = valid_record
    r = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)])
    assert r.status_code == 200
    body = r.json()
    assert body["valid"] is True
    assert body["prediction_performed"] is False
    assert all(c["status"] == "pass" for c in body["checks"]), body["checks"]
    assert body["record"]["fs_hz"] == 100.0 and body["record"]["n_samples"] == 1000
    assert body["record"]["leads"][3:6] == ["aVR", "aVL", "aVF"]
    assert list(work_dir.iterdir()) == []


def _ptbxl_fold(ecg_id: int) -> int:
    with (PROJECT_ROOT / "data" / "ptbxl" / "ptbxl_database.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if int(row["ecg_id"]) == ecg_id:
                return int(row["strat_fold"])
    raise LookupError(ecg_id)


def test_real_ptbxl_training_fold_record(client, work_dir):
    """Gerçek PTB-XL kaydı: ecg_id 1 (fold 3, eğitim fold'u). Fold 10 kullanılmaz."""
    assert _ptbxl_fold(1) in range(1, 9)
    base = PROJECT_ROOT / "data" / "ptbxl" / "records100" / "00000" / "00001_lr"
    r = upload(
        client, [("00001_lr.hea", base.with_suffix(".hea").read_bytes()), ("00001_lr.dat", base.with_suffix(".dat").read_bytes())]
    )
    body = r.json()
    assert r.status_code == 200 and body["valid"] is True, body
    assert list(work_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ([("rec01.dat", b"x")], "missing_header"),
        ([("rec01.hea", b"rec01 12 100 1000\n")], "missing_data"),
        ([], "missing_header"),
    ],
)
def test_missing_files(client, files, code):
    r = upload(client, files) if files else client.post("/validate", files={"other": ("x.txt", b"")})
    assert r.status_code == 400
    assert r.json()["error"]["code"] in (code, "bad_request")


def test_three_files_rejected(client, valid_record):
    hea, dat = valid_record
    r = upload(client, [("rec01.hea", hea), ("rec01.dat", dat), ("rec02.dat", dat)])
    assert r.status_code == 400 and r.json()["error"]["code"] == "too_many_files"


def test_name_mismatch(client, valid_record):
    hea, dat = valid_record
    r = upload(client, [("rec01.hea", hea), ("rec02.dat", dat)])
    assert r.status_code == 400 and r.json()["error"]["code"] == "name_mismatch"


def test_corrupted_header(client, valid_record, work_dir):
    _, dat = valid_record
    r = upload(client, [("rec01.hea", b"this is not a wfdb header at all\n???\n"), ("rec01.dat", dat)])
    body = r.json()
    assert r.status_code == 200 and body["valid"] is False
    assert check_status(body, "header") == "fail"
    assert check_status(body, "finite") == "skip"
    assert list(work_dir.iterdir()) == []


def test_binary_header_rejected_as_spoofed_extension(client, valid_record):
    _, dat = valid_record
    r = upload(client, [("rec01.hea", dat), ("rec01.dat", dat)])
    assert r.status_code == 400 and r.json()["error"]["code"] == "header_not_text"


def test_wrong_sampling_rate(client, record_dir):
    hea, dat = write_record(record_dir, fs=500)
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "sampling_rate") == "fail"
    assert check_status(body, "readable") == "skip"


@pytest.mark.parametrize("n_leads", [11, 13])
def test_wrong_lead_count(client, record_dir, n_leads):
    sig = synthetic_signal()
    if n_leads == 11:
        sig, names = sig[:, :11], LEADS[:11]
    else:
        sig, names = np.column_stack([sig, sig[:, 0]]), [*LEADS, "X"]
    hea, dat = write_record(record_dir, signal=sig, sig_names=names)
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False
    assert check_status(body, "n_leads") == "fail"
    assert check_status(body, "lead_order") == "fail"


def test_wrong_lead_order(client, record_dir):
    names = LEADS.copy()
    names[6], names[7] = names[7], names[6]  # V1 <-> V2
    hea, dat = write_record(record_dir, sig_names=names)
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "lead_order") == "fail"
    assert check_status(body, "n_leads") == "pass"


@pytest.mark.parametrize("n_samples", [900, 1200])
def test_wrong_sample_count(client, record_dir, n_samples):
    hea, dat = write_record(record_dir, signal=synthetic_signal(n=n_samples))
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "n_samples") == "fail"


def test_wrong_unit(client, record_dir):
    hea, dat = write_record(record_dir, units="uV")
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "units") == "fail"


def test_unsupported_format(client, record_dir):
    hea, dat = write_record(record_dir, fmt="212")
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "format") == "fail"


def test_truncated_data_file(client, valid_record):
    hea, dat = valid_record
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat[:-100])]).json()
    assert body["valid"] is False and check_status(body, "data_size") == "fail"


def test_nan_values(client, record_dir):
    sig = synthetic_signal()
    sig[200:210, 4] = np.nan  # WFDB biçim 16'da geçersiz örnek (-32768) olarak yazılır
    hea, dat = write_record(record_dir, signal=sig)
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "finite") == "fail"
    assert check_status(body, "flat_leads") == "skip"


def test_flat_lead(client, record_dir):
    sig = synthetic_signal()
    sig[:, 8] = 0.0  # V3 düz hat
    hea, dat = write_record(record_dir, signal=sig)
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "flat_leads") == "fail"
    assert "V3" in next(c["detail"] for c in body["checks"] if c["id"] == "flat_leads")


def test_all_zero_record(client, record_dir):
    hea, dat = write_record(record_dir, signal=np.zeros((1000, 12)))
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert body["valid"] is False and check_status(body, "flat_leads") == "fail"


def test_limb_inconsistency_is_warning_only(client, record_dir):
    sig = synthetic_signal()
    sig[:, 2] = -sig[:, 2]  # III işareti ters: Einthoven özdeşliği bozulur
    hea, dat = write_record(record_dir, signal=sig)
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert check_status(body, "limb_consistency") == "warn"
    assert body["valid"] is True  # karar bekleyen kural kesin ret olarak uygulanmaz


def test_extreme_amplitude_is_warning(client, record_dir):
    sig = synthetic_signal()
    sig[500, 7] = 12.0
    hea, dat = write_record(record_dir, signal=sig)
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    assert check_status(body, "amplitude") == "warn" and body["valid"] is True


def test_header_record_name_mismatch(client, record_dir):
    hea, dat = write_record(record_dir, name="rec01")
    body = upload(client, [("other.hea", hea), ("other.dat", dat)]).json()
    assert body["valid"] is False
    assert check_status(body, "record_name") == "fail" and check_status(body, "data_file") == "fail"


def test_no_prediction_fields_in_response(client, valid_record):
    hea, dat = valid_record
    body = upload(client, [("rec01.hea", hea), ("rec01.dat", dat)]).json()
    text = str(body).lower()
    for forbidden in ("predicted_age", 'prediction":', "confidence", "risk", "heart_age"):
        assert forbidden not in text
    assert set(body) == {"valid", "message", "record", "checks", "prediction_performed"}
