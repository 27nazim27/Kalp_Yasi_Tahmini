"""E01 Ensemble tahmin katmanı (CPU). Araştırma kodunu YALNIZCA ÇAĞIRIR; hiçbir adımı yeniden yazmaz.

Ön işleme sırası araştırmayla birebir aynıdır:
  1. Ham sinyal: wfdb.rdsamp (src/preprocess.py `_process_chunk` ile aynı okuma yolu) -> (1000, 12) mV, float64
  2. preprocess.bandpass(sig, preprocess.design_bandpass(cfg), cfg)  — 4. derece Butterworth 0,5–40 Hz, SOS, sıfır faz,
     tam 10 s üzerinde; ardından float32'ye çevrilir (X_filtered_mv.npy ile aynı)
  3. data.WINDOWS[window] ile 1–9 s (100:900) kırpma
  4. data.normalize(x, scheme, stats) — ilgili run'ın eğitim tabanlı norm_stats.json'u
  5. (1, 12, 800) -> her model ayrı ayrı (eval, no_grad)
  6. Ensemble = üç tahminin aritmetik ortalaması (araştırmada İKİNCİL analiz)

Checkpoint, config ve normalizasyon dosyaları tek kez okunur; SHA-256 özetleri kilit dosyasıyla eşleşmezse model
yüklenmez. Ağırlıklar doğrulanan baytların kendisinden yüklenir (doğrulama ile yükleme arasında dosya değişemez).
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from app.core.config import LOCK_FILE, PROJECT_ROOT
from app.core.research import data as research_data
from app.core.research import models as research_models
from app.core.research import preprocess as research_preprocess

log = logging.getLogger("ekg.inference")

E01_RUNS: dict[int, str] = {
    42: "runs/E01_primary/seed42_20261130_180543",
    123: "runs/E01_primary/seed123_20261130_182507",
    2026: "runs/E01_primary/seed2026_20261130_184117",
}
EXPECTED_WINDOW = "crop8s"
EXPECTED_NORMALIZATION = "per_lead_dataset"
EXPECTED_MODEL = "resnet1d"


class ModelLoadError(RuntimeError):
    """Checkpoint doğrulanamadı veya yapılandırma araştırmayla uyuşmuyor."""


class InferenceError(RuntimeError):
    """Model çıktısı geçersiz; sonuç döndürülmez."""


@dataclass(frozen=True)
class Member:
    seed: int
    run: str
    checkpoint_sha256: str
    window: str
    normalization: str
    stats: dict[str, Any]
    model: Any  # torch.nn.Module


@dataclass(frozen=True)
class EnsemblePrediction:
    ensemble_years: float
    members: tuple[tuple[int, float], ...]


def _read_verified(root: Path, rel: str, expected: dict[str, str]) -> tuple[bytes, str]:
    path = root / rel
    if rel not in expected:
        raise ModelLoadError(f"{rel}: kilit dosyasında özet yok")
    if not path.is_file():
        raise ModelLoadError(f"{rel}: dosya yok")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected[rel]:
        raise ModelLoadError(f"{rel}: SHA-256 uyuşmuyor")
    return raw, digest


class EnsembleE01:
    def __init__(self, members: list[Member]) -> None:
        self.members = members
        self._lock = threading.Lock()
        pp = research_preprocess()
        self._cfg = pp.PreprocessConfig()
        self._sos = pp.design_bandpass(self._cfg)
        self._bandpass = pp.bandpass
        self._data = research_data()

    # ------------------------------------------------------------------ yükleme
    @classmethod
    def load(cls, root: Path = PROJECT_ROOT, lock_file: Path = LOCK_FILE, runs: dict[int, str] | None = None) -> EnsembleE01:
        import torch  # ağır bağımlılık: yalnızca model yüklenirken

        try:
            expected: dict[str, str] = json.loads(lock_file.read_text(encoding="utf-8"))["sha256"]
        except Exception as exc:
            raise ModelLoadError("kilit dosyası okunamadı") from exc

        build_model = research_models().build_model
        members: list[Member] = []
        reference: tuple[Any, Any] | None = None
        for seed, run in (runs or E01_RUNS).items():
            ckpt, ckpt_sha = _read_verified(root, f"{run}/best.pt", expected)
            cfg_raw, _ = _read_verified(root, f"{run}/config.json", expected)
            stats_raw, _ = _read_verified(root, f"{run}/norm_stats.json", expected)
            cfg = json.loads(cfg_raw.decode("utf-8"))
            stats = json.loads(stats_raw.decode("utf-8"))

            d, m = cfg["data"], cfg["model"]
            if m["name"] != EXPECTED_MODEL or d["window"] != EXPECTED_WINDOW or d["normalization"] != EXPECTED_NORMALIZATION:
                raise ModelLoadError(f"{run}: yapılandırma araştırmanın E01 tanımıyla uyuşmuyor")
            if stats.get("window") != d["window"]:
                raise ModelLoadError(f"{run}: normalizasyon istatistikleri farklı pencereye ait")
            if reference is None:
                reference = (d, m)
            elif reference != (d, m):
                raise ModelLoadError(f"{run}: üç modelin veri/model yapılandırması aynı değil")

            model = build_model(cfg)
            state = torch.load(io.BytesIO(ckpt), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval()
            members.append(
                Member(seed, run, ckpt_sha, d["window"], d["normalization"], stats, model),
            )
        return cls(members)

    # ------------------------------------------------------------------ tahmin
    def preprocess(self, sig_mv: npt.NDArray[np.float64]) -> npt.NDArray[np.float32]:
        """Ham (1000, 12) mV -> filtrelenmiş, kırpılmış float32 (800, 12). Normalizasyon üye başına uygulanır."""
        if sig_mv.shape != (self._cfg.n_samples, len(self._cfg.leads)):
            raise InferenceError("sinyal boyutu beklenenden farklı")
        filtered = self._bandpass(np.asarray(sig_mv), self._sos, self._cfg).astype(self._cfg.dtype)
        cropped: npt.NDArray[np.float32] = filtered[self._data.WINDOWS[EXPECTED_WINDOW], :]
        return cropped

    def predict(self, sig_mv: npt.NDArray[np.float64]) -> EnsemblePrediction:
        import torch

        x = self.preprocess(sig_mv)
        outputs: list[tuple[int, float]] = []
        with self._lock, torch.no_grad():
            for mem in self.members:
                xn = self._data.normalize(x[None, ...], mem.normalization, mem.stats)  # (1, 800, 12) float32
                t = torch.from_numpy(np.ascontiguousarray(xn.transpose(0, 2, 1)))  # (1, 12, 800)
                y = mem.model(t).float().cpu().numpy()
                if y.shape != (1,) or not np.isfinite(y).all():
                    raise InferenceError("model çıktısı geçersiz")
                outputs.append((mem.seed, float(y[0])))
        ensemble = float(np.mean([v for _, v in outputs]))
        if not np.isfinite(ensemble):
            raise InferenceError("ensemble çıktısı geçersiz")
        return EnsemblePrediction(ensemble_years=ensemble, members=tuple(outputs))


# ---------------------------------------------------------------------- süreç düzeyinde tek örnek
_STATE: dict[str, Any] = {"model": None, "error": None}
_STATE_LOCK = threading.Lock()


def get_ensemble(*, load: bool = True) -> EnsembleE01 | None:
    """Modeli bir kez yükler. Yükleme başarısızsa None döner ve neden kaydedilir (servis 'model yok' bildirir)."""
    with _STATE_LOCK:
        if _STATE["model"] is None and _STATE["error"] is None and load:
            try:
                import torch

                torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
                loaded = EnsembleE01.load()
                _STATE["model"] = loaded
                log.info("E01 Ensemble yüklendi (CPU, %d model)", len(loaded.members))
            except Exception as exc:  # noqa: BLE001
                _STATE["error"] = type(exc).__name__
                log.error("Model yüklenemedi: %s", type(exc).__name__)
        model: EnsembleE01 | None = _STATE["model"]
        return model
