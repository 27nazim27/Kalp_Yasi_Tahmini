"""
verify_integrity.py
===================
Ham ve işlenmiş verinin kayıtlı SHA-256 manifestlerle birebir eşleştiğini doğrular.
Proje başka bir klasöre / sürücüye taşındıktan sonra çalıştırılmalıdır:

    python src/verify_integrity.py

Hiçbir dosyayı değiştirmez. Çıkış kodu: 0 = tüm dosyalar eşleşiyor, 1 = uyumsuzluk var.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ecg_audit  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PROC = os.path.join(DATA, "processed")


def _check(manifest: pd.DataFrame, base: str, path_col: str) -> dict:
    bad, missing = [], []
    for p, h in zip(manifest[path_col], manifest.sha256):
        f = os.path.join(base, p)
        if not os.path.exists(f):
            missing.append(p)
        elif ecg_audit.file_sha256(f) != h:
            bad.append(p)
    return {"n": len(manifest), "missing": missing, "changed": bad}


def verify() -> dict:
    raw = pd.read_csv(os.path.join(PROC, "raw_manifest_sha256.csv"))
    proc = pd.read_csv(os.path.join(PROC, "processed_manifest_sha256.csv"))
    res = {"raw": _check(raw, DATA, "path"), "processed": _check(proc, PROC, "file")}
    v2 = os.path.join(PROC, "v2", "manifest_v2_sha256.csv")
    if os.path.exists(v2):
        res["processed_v2"] = _check(pd.read_csv(v2), os.path.join(PROC, "v2"), "file")
    return res


if __name__ == "__main__":
    res = verify()
    ok = True
    for k, r in res.items():
        status = "OK" if not (r["missing"] or r["changed"]) else "HATA"
        ok &= status == "OK"
        print(f"{k:10s} {status}: {r['n']} dosya | eksik {len(r['missing'])} | değişmiş {len(r['changed'])}")
        for p in (r["missing"] + r["changed"])[:20]:
            print("   ", p)
    sys.exit(0 if ok else 1)
