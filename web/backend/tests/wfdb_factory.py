"""Testler için sentetik WFDB kayıtları. Fold 10 veya herhangi bir test verisi kullanılmaz.

Sentetik sinyal fizyolojik bir EKG iddiası taşımaz; yalnızca doğrulama kurallarını sınamak için
uzuv derivasyonu ilişkilerini (III = II − I, aVR = −(I+II)/2, aVL = I − II/2, aVF = II − I/2)
tam olarak sağlayan, düz hat içermeyen bir test sinyalidir.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def _gauss(t: np.ndarray, mu: float, sd: float) -> np.ndarray:
    return np.exp(-0.5 * ((t - mu) / sd) ** 2)


def synthetic_signal(n: int = 1000, fs: float = 100.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    beat = np.zeros(n)
    for tb in np.arange(0.3, n / fs, 0.85):
        beat += (
            1.0 * _gauss(t, tb, 0.025)
            - 0.15 * _gauss(t, tb + 0.04, 0.02)
            + 0.25 * _gauss(t, tb + 0.28, 0.06)
            + 0.10 * _gauss(t, tb - 0.17, 0.04)
        )
    lead_i = 0.7 * beat + rng.normal(0, 0.02, n)
    lead_ii = 1.0 * beat + rng.normal(0, 0.02, n)
    limb = [lead_i, lead_ii, lead_ii - lead_i, -(lead_i + lead_ii) / 2, lead_i - lead_ii / 2, lead_ii - lead_i / 2]
    chest = [k * beat + rng.normal(0, 0.02, n) for k in (-0.6, 0.4, 0.9, 1.3, 1.1, 0.8)]
    return np.column_stack(limb + chest)


def write_record(
    directory: Path,
    name: str = "rec01",
    signal: np.ndarray | None = None,
    fs: float = 100.0,
    units: str = "mV",
    sig_names: list[str] | None = None,
    fmt: str = "16",
) -> tuple[bytes, bytes]:
    """Kaydı yazar ve (.hea baytları, .dat baytları) döndürür."""
    sig = synthetic_signal() if signal is None else signal
    names = sig_names or LEADS[: sig.shape[1]]
    n = sig.shape[1]
    directory.mkdir(parents=True, exist_ok=True)
    wfdb.wrsamp(
        name,
        fs=fs,
        units=[units] * n,
        sig_name=list(names),
        p_signal=sig,
        fmt=[fmt] * n,
        adc_gain=[1000.0] * n,
        baseline=[0] * n,
        write_dir=str(directory),
    )
    return (directory / f"{name}.hea").read_bytes(), (directory / f"{name}.dat").read_bytes()
