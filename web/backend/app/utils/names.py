"""Güvenilmeyen dosya adlarının denetimi.

İstemcinin gönderdiği ad hiçbir zaman doğrudan dosya yolu olarak kullanılmaz. Ad yalnızca uzantı ve
kayıt eşleşmesini anlamak için incelenir; dizin bileşeni, sürücü harfi, '..', denetim karakteri veya
izin verilenler dışında karakter içeren adlar reddedilir.
"""

from __future__ import annotations

import re

# Kayıt adı: harf, rakam, alt çizgi, tire. İlk karakter harf/rakam. (PTB-XL: "00001_lr")
RECORD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_FORBIDDEN_CHARS = re.compile(r"[\x00-\x1f\x7f/\\:*?\"<>|]")


class UnsafeFilename(ValueError):
    pass


def split_upload_name(raw: str | None) -> tuple[str, str]:
    """İstemci dosya adını (kök, uzantı) olarak döndürür; uzantı küçük harfe çevrilir.

    Yalnızca ``<kayıt>.hea`` ve ``<kayıt>.dat`` biçimi kabul edilir; çift uzantı (``a.hea.exe``),
    yol bileşeni ve özel karakterler reddedilir.
    """
    if not raw or len(raw) > 80:
        raise UnsafeFilename("empty_or_long")
    if _FORBIDDEN_CHARS.search(raw) or ".." in raw:
        raise UnsafeFilename("forbidden_chars")
    stem, dot, ext = raw.rpartition(".")
    if not dot or not RECORD_NAME_RE.fullmatch(stem):
        raise UnsafeFilename("bad_stem")
    ext = ext.lower()
    if ext not in ("hea", "dat"):
        raise UnsafeFilename("bad_extension")
    return stem, ext


def is_safe_record_name(name: str) -> bool:
    return bool(RECORD_NAME_RE.fullmatch(name))
