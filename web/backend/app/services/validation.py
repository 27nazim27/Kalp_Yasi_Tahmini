"""WFDB kayıt doğrulaması (yalnız doğrulama; tahmin YOK).

Üç katman:
1. Yükleme  (`prepare_upload`): dosya sayısı, adlar, uzantılar, boyutlar, başlığın metin olması.
   Hata -> UploadError (HTTP 4xx). Bu katman diske hiçbir şey yazmaz.
2. Başlık   : WFDB başlığı rastgele adlı geçici dizinde ayrıştırılır; frekans, uzunluk, derivasyon
   sayısı/sırası, birim, biçim ve .dat boyutu araştırmanın veri sözleşmesiyle karşılaştırılır.
3. Sinyal   : yalnız başlık katmanı geçerse .dat yazılır; araştırmanın kendi denetim fonksiyonu
   (src/ecg_audit.audit_record) ve araştırma ön işlemesinin okuma yolu (wfdb.rdsamp) çalıştırılır.

Geçici dizin, sonuç ne olursa olsun `finally` bloğunda silinir. Kullanıcı dosyası saklanmaz.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import wfdb

from app.core.config import (
    EXPECTED_FMT,
    EXPECTED_FS,
    EXPECTED_LEADS,
    EXPECTED_SAMPLES,
    EXPECTED_UNIT,
    LIMB_RESIDUAL_WARN,
    Settings,
)
from app.core.research import ecg_audit
from app.schemas.api import CheckStatus, RecordSummary, ValidationCheck, ValidationResponse
from app.utils.names import UnsafeFilename, is_safe_record_name, split_upload_name

log = logging.getLogger("ekg.validation")

DISPLAY_LEAD = {"AVR": "aVR", "AVL": "aVL", "AVF": "aVF"}
SRC_RESEARCH = "Araştırma veri sözleşmesi (src/preprocess.py)"
SRC_AUDIT = "Araştırma kalite denetimi (src/ecg_audit.py)"
SRC_FORMAT = "WFDB biçim tutarlılığı"


@dataclass(frozen=True)
class UploadedFile:
    filename: str
    data: bytes


class UploadError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PreparedUpload:
    stem: str
    header: bytes
    data: bytes


# ------------------------------------------------------------------------------------------ katman 1
def prepare_upload(files: list[UploadedFile], settings: Settings) -> PreparedUpload:
    if len(files) > 2:
        raise UploadError(400, "too_many_files", "Yalnızca bir .hea ve bir .dat dosyası yükleyin.")
    parsed: dict[str, tuple[str, bytes]] = {}
    for f in files:
        try:
            stem, ext = split_upload_name(f.filename)
        except UnsafeFilename:
            raise UploadError(
                400, "invalid_filename", "Dosya adı geçersiz. Yalnızca <kayıt>.hea ve <kayıt>.dat kabul edilir."
            ) from None
        if ext in parsed:
            raise UploadError(400, "duplicate_type", f"Birden fazla .{ext} dosyası gönderildi.")
        parsed[ext] = (stem, f.data)

    if "hea" not in parsed:
        raise UploadError(400, "missing_header", "WFDB başlık dosyası (.hea) eksik.")
    if "dat" not in parsed:
        raise UploadError(400, "missing_data", "WFDB veri dosyası (.dat) eksik.")

    (hea_stem, hea), (dat_stem, dat) = parsed["hea"], parsed["dat"]
    if hea_stem != dat_stem:
        raise UploadError(400, "name_mismatch", ".hea ve .dat dosyaları aynı kayda ait olmalıdır (aynı dosya adı).")
    if not hea or not dat:
        raise UploadError(400, "empty_file", "Boş dosya yüklenemez.")
    if len(hea) > settings.max_header_bytes:
        raise UploadError(400, "header_too_large", "Başlık dosyası beklenenden büyük; geçerli bir WFDB başlığı değil.")
    if len(dat) > settings.max_dat_bytes:
        raise UploadError(413, "payload_too_large", "Yükleme boyutu sınırı (1 MB) aşıldı.")
    # Uzantı sahteciliği: WFDB başlığı düz ASCII metindir.
    if b"\x00" in hea:
        raise UploadError(400, "header_not_text", "Başlık dosyası metin değil; geçerli bir WFDB .hea dosyası yükleyin.")
    try:
        hea.decode("ascii")
    except UnicodeDecodeError:
        raise UploadError(400, "header_not_text", "Başlık dosyası metin değil; geçerli bir WFDB .hea dosyası yükleyin.") from None
    return PreparedUpload(stem=hea_stem, header=hea, data=dat)


# ------------------------------------------------------------------------------------------ katman 2–3
class _Checks:
    def __init__(self) -> None:
        self.items: list[ValidationCheck] = []

    def add(self, id_: str, label: str, status: CheckStatus, detail: str, source: str) -> None:
        self.items.append(ValidationCheck(id=id_, label=label, status=status, detail=detail, source=source))

    @property
    def failed(self) -> bool:
        return any(c.status == "fail" for c in self.items)

    def skip(self, *specs: tuple[str, str, str]) -> None:
        for id_, label, source in specs:
            self.add(id_, label, "skip", "Önceki kontrol başarısız olduğu için yapılmadı.", source)


SIGNAL_CHECKS = (
    ("readable", "Sinyal okunabilirliği", SRC_RESEARCH),
    ("finite", "NaN / sonsuz değer", SRC_RESEARCH),
    ("flat_leads", "Düz hat / sabit sinyal", SRC_AUDIT),
    ("limb_consistency", "Uzuv derivasyonu tutarlılığı", SRC_AUDIT),
    ("saturation", "Kırpılma (doygunluk)", SRC_AUDIT),
    ("amplitude", "Genlik aralığı", SRC_AUDIT),
)


def _fmt_num(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def _lead_display(names: list[str]) -> list[str]:
    return [DISPLAY_LEAD.get(n.upper(), n) for n in names]


def _header_checks(rec: Any, stem: str, dat_len: int, c: _Checks) -> RecordSummary:
    summary = RecordSummary(
        record_name=str(rec.record_name),
        fs_hz=float(rec.fs) if rec.fs is not None else None,
        n_samples=int(rec.sig_len) if rec.sig_len is not None else None,
        n_leads=int(rec.n_sig) if rec.n_sig is not None else None,
        leads=_lead_display(list(rec.sig_name or [])),
        units=sorted({str(u) for u in (rec.units or [])}),
        fmt=sorted({str(f) for f in (rec.fmt or [])}),
    )
    if summary.fs_hz and summary.n_samples:
        summary.duration_s = round(summary.n_samples / summary.fs_hz, 3)

    ok_name = rec.record_name == stem and is_safe_record_name(str(rec.record_name))
    c.add(
        "record_name",
        "Kayıt adı",
        "pass" if ok_name else "fail",
        "Başlıktaki kayıt adı dosya adıyla aynı." if ok_name else "Başlıktaki kayıt adı yüklenen dosya adıyla eşleşmiyor.",
        SRC_FORMAT,
    )

    files = set(rec.file_name or [])
    ok_file = files == {f"{stem}.dat"}
    c.add(
        "data_file",
        "Veri dosyası eşleşmesi",
        "pass" if ok_file else "fail",
        "Tüm derivasyonlar yüklenen .dat dosyasını gösteriyor."
        if ok_file
        else "Başlık, yüklenen .dat dosyasından farklı bir veri dosyasına başvuruyor.",
        SRC_FORMAT,
    )

    fs_ok = rec.fs is not None and float(rec.fs) == EXPECTED_FS
    c.add(
        "sampling_rate",
        "Örnekleme frekansı",
        "pass" if fs_ok else "fail",
        f"{_fmt_num(float(rec.fs or 0), 0)} Hz" + ("" if fs_ok else " — beklenen 100 Hz."),
        SRC_RESEARCH,
    )

    len_ok = rec.sig_len == EXPECTED_SAMPLES
    c.add(
        "n_samples",
        "Örnek sayısı (süre)",
        "pass" if len_ok else "fail",
        f"{rec.sig_len} örnek" + ("" if len_ok else " — beklenen 1000 örnek (100 Hz'de 10 s)."),
        SRC_RESEARCH,
    )

    names = [str(n).upper() for n in (rec.sig_name or [])]
    nsig_ok = rec.n_sig == len(EXPECTED_LEADS)
    c.add(
        "n_leads",
        "Derivasyon sayısı",
        "pass" if nsig_ok else "fail",
        f"{rec.n_sig} derivasyon" + ("" if nsig_ok else " — beklenen 12."),
        SRC_RESEARCH,
    )

    order_ok = tuple(names) == EXPECTED_LEADS
    if order_ok:
        c.add("lead_order", "Derivasyon adları ve sırası", "pass", "I, II, III, aVR, aVL, aVF, V1–V6", SRC_RESEARCH)
    else:
        missing = [DISPLAY_LEAD.get(x, x) for x in EXPECTED_LEADS if x not in names]
        detail = f"Eksik derivasyon: {', '.join(missing)}." if missing else "Derivasyon sırası beklenen sırayla uyuşmuyor."
        c.add(
            "lead_order",
            "Derivasyon adları ve sırası",
            "fail",
            detail + " Beklenen: I, II, III, aVR, aVL, aVF, V1–V6.",
            SRC_RESEARCH,
        )

    units_ok = bool(rec.units) and all(str(u) == EXPECTED_UNIT for u in rec.units)
    c.add(
        "units",
        "Birim",
        "pass" if units_ok else "fail",
        "mV" if units_ok else f"Birim {', '.join(summary.units or ['?'])} — beklenen mV.",
        SRC_RESEARCH,
    )

    fmt_ok = bool(rec.fmt) and all(str(f) == EXPECTED_FMT for f in rec.fmt)
    c.add(
        "format",
        "Kayıt biçimi",
        "pass" if fmt_ok else "fail",
        "WFDB biçim 16" if fmt_ok else "Yalnızca PTB-XL ile aynı WFDB biçimi (16) desteklenir.",
        SRC_FORMAT,
    )

    layout_ok = (
        all(not o for o in (rec.byte_offset or []))
        and all(not s for s in (rec.skew or []))
        and all((s or 1) == 1 for s in (rec.samps_per_frame or []))
    )
    expected_bytes = int(rec.n_sig or 0) * int(rec.sig_len or 0) * 2
    size_ok = layout_ok and fmt_ok and dat_len == expected_bytes
    c.add(
        "data_size",
        "Veri dosyası boyutu",
        "pass" if size_ok else "fail",
        f"{dat_len} bayt" + ("" if size_ok else f" — başlıkla tutarlı değil (beklenen {expected_bytes} bayt)."),
        SRC_FORMAT,
    )
    return summary


def _signal_checks(tmp: Path, stem: str, c: _Checks) -> npt.NDArray[np.float64] | None:
    """Sinyal kontrolleri. Tüm kontroller çalıştıysa okunan ham sinyali (1000, 12) mV döndürür."""
    audit = ecg_audit()
    a = audit.audit_record((str(tmp), stem, 0))
    try:
        sig, _fields = wfdb.rdsamp(str(tmp / stem))  # araştırma ön işlemesiyle aynı okuma yolu
        sig = np.asarray(sig, dtype=np.float64)
    except Exception:  # noqa: BLE001 — bozuk veri; ayrıntı istemciye verilmez
        sig = None

    readable = bool(a.get("read_ok")) and sig is not None and sig.shape == (EXPECTED_SAMPLES, len(EXPECTED_LEADS))
    c.add(
        "readable",
        "Sinyal okunabilirliği",
        "pass" if readable else "fail",
        "12 × 1000 örnek okundu." if readable else "Sinyal okunamadı veya boyutu başlıkla uyuşmuyor.",
        SRC_RESEARCH,
    )
    if not readable or sig is None:
        c.skip(*SIGNAL_CHECKS[1:])
        return None

    n_bad = int((~np.isfinite(sig)).sum()) + int(a.get("n_nan", 0)) + int(a.get("n_inf", 0))
    c.add(
        "finite",
        "NaN / sonsuz değer",
        "pass" if n_bad == 0 else "fail",
        "Tüm değerler sonlu." if n_bad == 0 else f"{int((~np.isfinite(sig)).sum())} geçersiz örnek (NaN/sonsuz).",
        SRC_RESEARCH,
    )
    if n_bad:
        c.skip(*SIGNAL_CHECKS[2:])
        return None

    flat = [DISPLAY_LEAD.get(x.upper(), x) for x in str(a.get("flat_leads", "")).split(",") if x]
    rule = f"std < {_fmt_num(audit.FLAT_STD_MV, 2)} mV veya ≥ {_fmt_num(audit.FLAT_RUN_S, 0)} s sabit"
    c.add(
        "flat_leads",
        "Düz hat / sabit sinyal",
        "pass" if not flat else "fail",
        "Düz hat derivasyonu yok." if not flat else f"Düz hat: {', '.join(flat)} ({rule}).",
        SRC_AUDIT,
    )

    ein, gol = a.get("einthoven_resid"), a.get("goldberger_resid")
    if ein is None or gol is None:
        c.add("limb_consistency", "Uzuv derivasyonu tutarlılığı", "skip", "Hesaplanamadı.", SRC_AUDIT)
    else:
        worst = max(float(ein), float(gol))
        status: CheckStatus = "pass" if worst <= LIMB_RESIDUAL_WARN else "warn"
        detail = f"Einthoven artığı {_fmt_num(float(ein))}, Goldberger artığı {_fmt_num(float(gol))}"
        if status == "warn":
            detail += f" — {_fmt_num(LIMB_RESIDUAL_WARN, 2)} eşiğini aşıyor (uyarı; kayıt reddedilmez)."
        c.add("limb_consistency", "Uzuv derivasyonu tutarlılığı", status, detail, SRC_AUDIT)

    sat = [DISPLAY_LEAD.get(x.upper(), x) for x in str(a.get("sat_leads", "")).split(",") if x]
    c.add(
        "saturation",
        "Kırpılma (doygunluk)",
        "pass" if not sat else "warn",
        "Kırpılma işareti yok." if not sat else f"Olası kırpılma: {', '.join(sat)} (araştırmada yumuşak bayrak).",
        SRC_AUDIT,
    )

    ext = [DISPLAY_LEAD.get(x.upper(), x) for x in str(a.get("extreme_leads", "")).split(",") if x]
    c.add(
        "amplitude",
        "Genlik aralığı",
        "pass" if not ext else "warn",
        f"|genlik| ≤ {_fmt_num(audit.EXTREME_MV, 0)} mV."
        if not ext
        else f"|genlik| > {_fmt_num(audit.EXTREME_MV, 0)} mV: {', '.join(ext)} (araştırmada yumuşak bayrak).",
        SRC_AUDIT,
    )
    out: npt.NDArray[np.float64] = np.asarray(sig, dtype=np.float64)
    return out


HEADER_CHECKS = (
    ("record_name", "Kayıt adı", SRC_FORMAT),
    ("data_file", "Veri dosyası eşleşmesi", SRC_FORMAT),
    ("sampling_rate", "Örnekleme frekansı", SRC_RESEARCH),
    ("n_samples", "Örnek sayısı (süre)", SRC_RESEARCH),
    ("n_leads", "Derivasyon sayısı", SRC_RESEARCH),
    ("lead_order", "Derivasyon adları ve sırası", SRC_RESEARCH),
    ("units", "Birim", SRC_RESEARCH),
    ("format", "Kayıt biçimi", SRC_FORMAT),
    ("data_size", "Veri dosyası boyutu", SRC_FORMAT),
)


def validate_record(upload: PreparedUpload, settings: Settings) -> ValidationResponse:
    """Yalnız doğrulama (POST /validate)."""
    return validate_with_signal(upload, settings)[0]


def validate_with_signal(upload: PreparedUpload, settings: Settings) -> tuple[ValidationResponse, npt.NDArray[np.float64] | None]:
    """Doğrulama sonucu ve — YALNIZCA kayıt geçerliyse — araştırmanın okuma yoluyla okunmuş ham sinyal (1000, 12) mV."""
    c = _Checks()
    summary = RecordSummary()
    tmp = Path(tempfile.mkdtemp(prefix="ekg-", dir=settings.temp_root))
    try:
        (tmp / f"{upload.stem}.hea").write_bytes(upload.header)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rec = wfdb.rdheader(str(tmp / upload.stem))
            if not isinstance(rec, wfdb.Record) or isinstance(rec, wfdb.MultiRecord):
                raise ValueError("multi-segment")
            c.add("header", "Başlık ayrıştırma", "pass", "WFDB başlığı okundu.", SRC_FORMAT)
        except Exception:  # noqa: BLE001 — bozuk başlık; ayrıntı istemciye verilmez
            c.add("header", "Başlık ayrıştırma", "fail", "Başlık dosyası geçerli bir WFDB başlığı değil.", SRC_FORMAT)
            c.skip(*HEADER_CHECKS, *SIGNAL_CHECKS)
            return _response(False, summary, c), None

        summary = _header_checks(rec, upload.stem, len(upload.data), c)
        if c.failed:
            c.skip(*SIGNAL_CHECKS)
            return _response(False, summary, c), None

        (tmp / f"{upload.stem}.dat").write_bytes(upload.data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sig = _signal_checks(tmp, upload.stem, c)
        valid = not c.failed and sig is not None
        return _response(valid, summary, c), (sig if valid else None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp.exists():  # pragma: no cover — Windows'ta açık tanıtıcı kalırsa kayda geç
            log.error("Geçici dizin silinemedi")


def _response(valid: bool, summary: RecordSummary, c: _Checks) -> ValidationResponse:
    message = (
        "Kayıt, araştırmanın veri gereksinimlerini karşılıyor."
        if valid
        else "Başarısız kontroller aşağıda listelenmiştir; bu kayıt modele gönderilmez."
    )
    return ValidationResponse(valid=valid, message=message, record=summary, checks=c.items)
