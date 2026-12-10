"""
data.py
=======
Model aşaması için analiz kapsamı (scope) kuralları ve veri erişimi.

Bu modül `data/processed/` içeriğini YALNIZCA OKUR; hiçbir dosyayı değiştirmez ve yeni veri
kopyası üretmez. Kırpma ve normalizasyon, memory-mapped dizi üzerinde anında (on-the-fly) uygulanır.

Kurallar
--------
* Kalp pili (pacing): `pacemaker` sütunu dolu VEYA scp_codes içinde 'PACE' kodu var.
  Birincil analizde eğitim ve doğrulama kümelerinden çıkarılır; testte tutulur ve alt grup
  olarak ayrı raporlanır (metadata'dan silinmez).
* Zaman penceresi: 'full' = 0-10 s (1000 örnek), 'crop8s' = 1-9 s (800 örnek). Filtrenin kenar
  geçici yanıtından etkilenen ilk/son 1 s'yi dışarıda bırakır.
* Normalizasyon: istatistikler YALNIZCA train satırlarından öğrenilir (`fit_norm_stats` başka
  satırları reddeder); val/test'e aynı train istatistikleri uygulanır.
"""
from __future__ import annotations

import ast
import json
import os

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

WINDOWS = {"full": slice(0, 1000), "crop8s": slice(100, 900)}
PRIMARY_WINDOW = "crop8s"
PRIMARY_NORM = "per_lead_dataset"
COMPARISON_NORMS = ("none", "global")


# ----------------------------------------------------------------------------- yükleme
def load_processed(processed_dir: str = PROCESSED_DIR):
    """(X memmap salt-okunur, metadata, normalization_stats) döndürür."""
    X = np.load(os.path.join(processed_dir, "X_filtered_mv.npy"), mmap_mode="r")
    md = pd.read_csv(os.path.join(processed_dir, "metadata.csv"), index_col="ecg_id")
    with open(os.path.join(processed_dir, "normalization_stats.json"), encoding="utf-8") as fh:
        stats = json.load(fh)
    if len(X) != len(md) or not (md.row.values == np.arange(len(md))).all():
        raise RuntimeError("X ve metadata satırları uyumsuz")
    return X, md, stats


def pacing_flags(md: pd.DataFrame) -> pd.DataFrame:
    """Kalp pili tanımları: sütun notu, PACE tanı kodu ve birleşimi."""
    pace_code = md.scp_codes.apply(lambda s: "PACE" in ast.literal_eval(s))
    return pd.DataFrame({"pm_column": md.flag_pacemaker.astype(bool), "pm_scp_code": pace_code,
                         "pacing_any": md.flag_pacemaker.astype(bool) | pace_code}, index=md.index)


def analysis_scope(md: pd.DataFrame, exclude_pacing: bool = True) -> pd.DataFrame:
    """Her kayıt için kapsam maskeleri. Hiçbir kayıt silinmez; yalnızca kullanım kuralı tanımlanır.
    - use_train / use_val : birincil analizde model eğitimi ve erken durdurmada kullanılır
    - use_test            : test değerlendirmesi (pacing dahil; ayrıca alt grup olarak raporlanır)
    - test_subgroup_pacing: testteki pacing alt grubu"""
    pf = pacing_flags(md)
    keep = ~pf.pacing_any if exclude_pacing else pd.Series(True, index=md.index)
    return pd.DataFrame({
        "split": md.split,
        "pacing_any": pf.pacing_any,
        "use_train": (md.split == "train") & keep,
        "use_val": (md.split == "val") & keep,
        "use_test": md.split == "test",
        "test_subgroup_pacing": (md.split == "test") & pf.pacing_any,
    }, index=md.index)


# ----------------------------------------------------------------------------- normalizasyon
def fit_norm_stats(X: np.ndarray, md: pd.DataFrame, rows: np.ndarray, window: str = "full",
                   chunk: int = 1024) -> dict:
    """Derivasyon bazlı ve global ortalama/std. Yalnızca train satırlarını kabul eder."""
    rows = np.sort(np.asarray(rows))
    splits = set(md.split.values[rows])
    if splits != {"train"}:
        raise ValueError(f"Normalizasyon istatistikleri yalnızca train'den öğrenilebilir; verilen: {splits}")
    sl = WINDOWS[window]
    s1 = np.zeros(X.shape[2]); s2 = np.zeros(X.shape[2]); cnt = 0
    for k in range(0, len(rows), chunk):
        x = np.asarray(X[rows[k:k + chunk], sl, :], dtype=np.float64)
        s1 += x.sum((0, 1)); s2 += (x ** 2).sum((0, 1)); cnt += x.shape[0] * x.shape[1]
    mean = s1 / cnt
    std = np.sqrt(s2 / cnt - mean ** 2)
    gmean = s1.sum() / (cnt * X.shape[2])
    return {"n_train_records": int(len(rows)), "window": window, "per_lead_mean": mean.tolist(),
            "per_lead_std": std.tolist(), "global_mean": float(gmean),
            "global_std": float(np.sqrt(s2.sum() / (cnt * X.shape[2]) - gmean ** 2))}


def normalize(x: np.ndarray, scheme: str, stats: dict) -> np.ndarray:
    """preprocess.apply_normalization ile aynı tanım; yalnızca train-tabanlı şemalara izin verir."""
    x = np.asarray(x, dtype=np.float32)
    if scheme == "none":
        return x.copy()
    if scheme == "global":
        return (x - np.float32(stats["global_mean"])) / np.float32(stats["global_std"])
    if scheme == "per_lead_dataset":
        return (x - np.asarray(stats["per_lead_mean"], np.float32)) / np.asarray(stats["per_lead_std"], np.float32)
    raise ValueError(f"Desteklenmeyen şema: {scheme}")


# ----------------------------------------------------------------------------- erişim
def get_batch(X, rows, window: str = PRIMARY_WINDOW, scheme: str = PRIMARY_NORM, stats: dict | None = None):
    """Satırları memmap'ten okur, pencereyi keser, normalize eder: (n, T, 12) float32."""
    rows = np.asarray(rows)
    order = np.argsort(rows)
    x = np.asarray(X[rows[order], WINDOWS[window], :])
    x = x[np.argsort(order)]
    return normalize(x, scheme, stats) if stats is not None else x.astype(np.float32)


try:
    import torch
    from torch.utils.data import Dataset

    class ECGAgeDataset(Dataset):
        """Torch Dataset: (12, T) float32 sinyal, yaş hedefi. Veri kopyalanmaz."""

        def __init__(self, X, md, rows, stats, window=PRIMARY_WINDOW, scheme=PRIMARY_NORM):
            self.X, self.rows, self.stats = X, np.asarray(rows), stats
            self.window, self.scheme = window, scheme
            self.y = md.age.values.astype(np.float32)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            x = normalize(np.asarray(self.X[r, WINDOWS[self.window], :]), self.scheme, self.stats)
            return torch.from_numpy(np.ascontiguousarray(x.T)), torch.tensor(self.y[r])
except ImportError:  # torch yoksa veri modülü yine kullanılabilir
    ECGAgeDataset = None


# ============================================================================= v2 kohortu
V2_DIR = os.path.join(PROCESSED_DIR, "v2")
PACING_POLICIES = {
    "exclude_definite": ("definite",),                       # birincil
    "exclude_definite_and_possible": ("definite", "possible"),  # duyarlılık
    "include_all": (),                                       # duyarlılık
}


class ECGStore:
    """v2 kohortu: ana memmap (v1, değişmez) + ek memmap (geri alınan kayıtlar). Salt-okunur.
    Satırlar metadata_v2.idx (0..N-1) ile adreslenir."""

    def __init__(self, processed_dir: str = PROCESSED_DIR):
        v2 = os.path.join(processed_dir, "v2")
        self.X_main = np.load(os.path.join(processed_dir, "X_filtered_mv.npy"), mmap_mode="r")
        self.X_sup = np.load(os.path.join(v2, "X_supplement_mv.npy"), mmap_mode="r")
        self.meta = pd.read_csv(os.path.join(v2, "metadata_v2.csv"), index_col="ecg_id")
        if not (self.meta.idx.values == np.arange(len(self.meta))).all():
            raise RuntimeError("metadata_v2.idx sıralı değil")
        self._src = (self.meta.source.values == "supplement").astype(np.int8)
        self._row = self.meta.src_row.values.astype(np.int64)

    def __len__(self):
        return len(self.meta)

    def get(self, idx, window: str = PRIMARY_WINDOW) -> np.ndarray:
        """(n, T, 12) float32; istenen sırayı korur, memmap'ten sıralı okur."""
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(idx), WINDOWS[window].stop - WINDOWS[window].start, 12), np.float32)
        for s, X in ((0, self.X_main), (1, self.X_sup)):
            pos = np.where(self._src[idx] == s)[0]
            if len(pos):
                rows = self._row[idx[pos]]
                order = np.argsort(rows)
                out[pos[order]] = X[rows[order], WINDOWS[window], :]
        return out


def scope_v2(meta: pd.DataFrame, pacing_policy: str = "exclude_definite", subset: str | None = None,
             exclude_ids=()) -> pd.DataFrame:
    """Kapsam maskeleri (kayıt silinmez). subset='norm_100' → yalnız sağlıklı (ileriki aşama).
    exclude_ids: deney konfigürasyonunda gerekçesiyle listelenen ve train/val kapsamından çıkarılan kayıtlar
    (yalnız train/val folds'taki kayıtlar kabul edilir; test kümesi küçültülemez)."""
    exclude_ids = [int(e) for e in exclude_ids]
    unknown = set(exclude_ids) - set(meta.index)
    if unknown:
        raise ValueError(f"Kohortta olmayan ecg_id: {sorted(unknown)}")
    if exclude_ids and (meta.loc[exclude_ids, "split"] == "test").any():
        raise ValueError("Test kümesinden kayıt çıkarılamaz")
    drop = meta.pacing_class.isin(PACING_POLICIES[pacing_policy]) | meta.index.isin(exclude_ids)
    keep = ~drop
    if subset == "norm_100":
        keep &= meta.norm_100.astype(bool)
    elif subset is not None:
        raise ValueError(subset)
    return pd.DataFrame({
        "split": meta.split, "pacing_class": meta.pacing_class,
        "use_train": (meta.split == "train") & keep,
        "use_val": (meta.split == "val") & keep,
        "use_test": meta.split == "test",             # test asla küçültülmez; alt gruplar ayrı raporlanır
    }, index=meta.index)


def fit_norm_stats_v2(store: ECGStore, train_idx, scope: pd.DataFrame, window: str = PRIMARY_WINDOW,
                      chunk: int = 1024) -> dict:
    """Yalnızca ilgili deneyin eğitim kapsamındaki satırlardan öğrenir; başka satır gelirse reddeder."""
    train_idx = np.sort(np.asarray(train_idx, dtype=np.int64))
    allowed = set(store.meta.idx.values[scope.use_train.values])
    if not set(train_idx.tolist()) <= allowed or set(store.meta.split.values[train_idx]) != {"train"}:
        raise ValueError("Normalizasyon istatistikleri yalnızca deneyin eğitim kapsamından öğrenilebilir")
    s1 = np.zeros(12); s2 = np.zeros(12); cnt = 0
    for k in range(0, len(train_idx), chunk):
        x = store.get(train_idx[k:k + chunk], window).astype(np.float64)
        s1 += x.sum((0, 1)); s2 += (x ** 2).sum((0, 1)); cnt += x.shape[0] * x.shape[1]
    mean = s1 / cnt
    gmean = s1.sum() / (cnt * 12)
    return {"n_train_records": int(len(train_idx)), "window": window, "per_lead_mean": mean.tolist(),
            "per_lead_std": np.sqrt(s2 / cnt - mean ** 2).tolist(), "global_mean": float(gmean),
            "global_std": float(np.sqrt(s2.sum() / (cnt * 12) - gmean ** 2)),
            "train_idx_sha1": __import__("hashlib").sha1(train_idx.tobytes()).hexdigest()}


try:
    import torch
    from torch.utils.data import Dataset as _TDS

    class ECGStoreDataset(_TDS):
        """(12, T) float32 sinyal + yaş. Normalizasyon train istatistikleriyle anında uygulanır."""

        def __init__(self, store: ECGStore, idx, stats: dict, window=PRIMARY_WINDOW, scheme=PRIMARY_NORM):
            self.store, self.idx, self.stats = store, np.asarray(idx, np.int64), stats
            self.window, self.scheme = window, scheme
            self.y = store.meta.age.values.astype(np.float32)

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, i):
            j = self.idx[i]
            x = normalize(self.store.get([j], self.window)[0], self.scheme, self.stats)
            return torch.from_numpy(np.ascontiguousarray(x.T)), torch.tensor(self.y[j]), int(j)
except ImportError:
    ECGStoreDataset = None
