"""Araştırma kodunun salt-okunur ve doğrulanmış biçimde yüklenmesi.

Kurallar:
* Araştırma dosyaları DEĞİŞTİRİLMEZ, kopyalanmaz. Modül dosya yolundan yüklenir; ``sys.path`` değişmez.
* Yükleme sırasında bayt kodu yazılmaz (``src/__pycache__`` altına dosya oluşmaz).
* Dosyanın SHA-256 özeti beklenen değerle eşleşmezse modül yüklenmez: araştırma kodu sessizce
  değişirse web katmanı farklı davranmak yerine "hazır değil" durumuna geçer.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

from app.core.config import RESEARCH_SRC

# 2026-12-02 itibarıyla araştırma dosyalarının özetleri (Aşama 3 başlangıcında kaydedildi).
RESEARCH_MODULE_SHA256 = {
    "ecg_audit.py": "a30ea73f16c6935a15317e72ac37bad190263462f7f35398ade5443365e368ed",
    "preprocess.py": "bf5439035877149abb305f26be0cce3d83debddf0db8f8bc7d7fc7ed22e22c68",
    "data.py": "9200aa4a517e5a28d2714d57f6a88bf65989902e226013019b5066f86528d758",
    "models.py": "648755e04f8f524f15ae02bcbbac1f70aff1a6d6e7849dd02f5e45d54a9ded14",
}


class ResearchIntegrityError(RuntimeError):
    """Araştırma modülü bulunamadı veya özeti beklenenle eşleşmiyor."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_research_module(filename: str, *, src_dir: Path = RESEARCH_SRC, expected: str | None = None) -> ModuleType:
    """Araştırma modülünü özet doğrulamasından sonra, bayt kodu yazmadan yükler."""
    path = src_dir / filename
    expected = expected or RESEARCH_MODULE_SHA256.get(filename)
    if expected is None:
        raise ResearchIntegrityError(f"{filename}: beklenen özet tanımlı değil")
    if not path.is_file():
        raise ResearchIntegrityError(f"{filename}: dosya bulunamadı")
    actual = sha256_file(path)
    if actual != expected:
        raise ResearchIntegrityError(f"{filename}: SHA-256 uyuşmuyor")

    module_name = f"ekg_research_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ResearchIntegrityError(f"{filename}: yüklenemedi")
    module = importlib.util.module_from_spec(spec)
    previous_bytecode = sys.dont_write_bytecode
    previous_path = list(sys.path)
    sys.dont_write_bytecode = True
    # dataclass gibi yapılar modülün sys.modules içinde kayıtlı olmasını ister.
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        sys.dont_write_bytecode = previous_bytecode
        # src/preprocess.py yüklenirken sys.path'e src/ ekler; web katmanında kalıcı yan etki bırakılmaz.
        sys.path[:] = previous_path
    return module


@lru_cache(maxsize=1)
def ecg_audit() -> ModuleType:
    """Araştırmanın kayıt denetim modülü (src/ecg_audit.py): audit_record ve eşikleri."""
    return load_research_module("ecg_audit.py")


def _verify_dependency(filename: str) -> None:
    """Bir araştırma modülünün dolaylı içe aktardığı dosyanın da özetini doğrular."""
    path = RESEARCH_SRC / filename
    if not path.is_file() or sha256_file(path) != RESEARCH_MODULE_SHA256[filename]:
        raise ResearchIntegrityError(f"{filename}: SHA-256 uyuşmuyor")


@lru_cache(maxsize=1)
def preprocess() -> ModuleType:
    """Araştırma ön işlemesi (src/preprocess.py): PreprocessConfig, design_bandpass, bandpass.
    Bu modül kendi içinde `import ecg_audit` yapar; o dosyanın özeti de doğrulanır."""
    _verify_dependency("ecg_audit.py")
    return load_research_module("preprocess.py")


@lru_cache(maxsize=1)
def data() -> ModuleType:
    """Araştırma veri modülü (src/data.py): WINDOWS ve normalize."""
    return load_research_module("data.py")


@lru_cache(maxsize=1)
def models() -> ModuleType:
    """Araştırma model modülü (src/models.py): build_model (ResNet1D)."""
    return load_research_module("models.py")


def research_status() -> dict[str, bool]:
    """Her araştırma modülü için özet doğrulamasının sonucu (yükleme yapmadan)."""
    out = {}
    for name, expected in RESEARCH_MODULE_SHA256.items():
        path = RESEARCH_SRC / name
        out[name] = path.is_file() and sha256_file(path) == expected
    return out
