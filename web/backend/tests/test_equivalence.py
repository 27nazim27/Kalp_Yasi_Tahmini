"""İki katmanlı doğrulama ölçütü (fold 9 alt kümesi). Tam küme: scripts/verify_fold9_equivalence.py (2104 kayıt).

A. Hesaplama doğruluğu: web CPU float32 ↔ tam float32/float64 referans, aynı girdi   ≤ 1e-4 yıl
B. Tarihsel uyum     : web CPU ↔ kayıtlı val_predictions.csv (GPU TF32 ile üretilmiş) ≤ 0,02 yıl
Yalnızca fold 9 kullanılır; fold 10 kullanılmaz.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_fold9_equivalence.py"


@pytest.fixture(scope="module")
def verifier() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_fold9_equivalence", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def summary(verifier: ModuleType) -> dict:
    return verifier.run(limit=48)


def test_only_fold9_used(summary: dict) -> None:
    assert summary["fold"] == 9 and summary["fold10_used"] is False
    assert summary["n_records"] == 48


def test_A_computational_accuracy(summary: dict) -> None:
    a = summary["A_computational_accuracy"]
    assert a["tolerance_years"] == 1e-4
    for ref, per_seed in a["max_abs_diff_years"].items():
        for seed, diff in per_seed.items():
            assert diff <= 1e-4, f"{ref} tohum {seed}: {diff}"
    assert a["passed"] is True


def test_B_historical_agreement(summary: dict) -> None:
    b = summary["B_historical_agreement"]
    assert b["tolerance_years"] == 0.02
    for seed, v in b["per_seed"].items():
        assert v["max_abs_diff"] <= 0.02, f"tohum {seed}: {v['max_abs_diff']}"
    assert b["ensemble_vs_mean_of_recorded_max_abs_diff"] <= 0.02
    assert "Birebir eşdeğerlik değildir" in b["interpretation"]


def test_fold_guard_rejects_non_fold9(verifier: ModuleType) -> None:
    """ecg_id 1 fold 3'tedir; doğrulama betiği fold 9 dışı kaydı kabul etmeden durmalıdır."""
    with pytest.raises(SystemExit):
        verifier.fold9_paths({1})
