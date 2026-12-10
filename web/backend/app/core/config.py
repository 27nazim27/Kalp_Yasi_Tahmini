"""Uygulama ayarları. Değerler ortam değişkenleriyle değiştirilebilir; varsayılanlar güvenli taraftadır.

Bu backend hiçbir harici API, bulut servisi veya telemetri kullanmaz (kalıcı proje kuralı).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# web/backend/app/core/config.py -> proje kökü 4 üst dizin yukarıda
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RESEARCH_SRC = PROJECT_ROOT / "src"
LOCK_FILE = PROJECT_ROOT / "reports" / "final_evaluation_protocol" / "model_selection_lock.json"

# Araştırmanın veri sözleşmesi (src/preprocess.py PreprocessConfig, LEADS ile aynı).
EXPECTED_FS = 100.0
EXPECTED_SAMPLES = 1000
EXPECTED_LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
EXPECTED_UNIT = "mV"
EXPECTED_FMT = "16"  # PTB-XL kayıt biçimi: 16 bit iki tümleyen, örnek başına 2 bayt

# Uzuv derivasyonu tutarlılığı eşiği (src/preprocess.py: einthoven_max = goldberger_max = 0.10).
# Bu aşamada yalnız UYARI olarak raporlanır; kesin ret kuralı kullanıcı kararı bekliyor (bkz. README).
LIMB_RESIDUAL_WARN = 0.10


@dataclass(frozen=True)
class Settings:
    max_request_bytes: int = 1_000_000  # toplam yükleme sınırı: 1 MB
    max_header_bytes: int = 64 * 1024
    max_dat_bytes: int = 1_000_000
    temp_root: Path = field(default_factory=lambda: Path(tempfile.gettempdir()))
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)
    enable_docs: bool = False
    load_model: bool = True


def load_settings() -> Settings:
    origins = os.environ.get("EKG_CORS_ORIGINS")
    temp_root = os.environ.get("EKG_TEMP_ROOT")
    return Settings(
        temp_root=Path(temp_root) if temp_root else Path(tempfile.gettempdir()),
        cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()) if origins else ("http://localhost:3000",),
        enable_docs=os.environ.get("EKG_ENABLE_DOCS") == "1",
        load_model=os.environ.get("EKG_LOAD_MODEL", "1") != "0",
    )
