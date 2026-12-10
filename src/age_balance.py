"""
age_balance.py
==============
E09 (yaş-grubu ağırlıklı L1) ve E10 (yaş-grubu dengeli örnekleme) için ortak, İSTEĞE BAĞLI bileşenler.
Protokol: reports/age_bias_analysis/deney_protokolu_E09_E10.md

Matematik (α = 0.5, karekök dengeleme):
    n_g  = train_idx içindeki g grubunun kayıt sayısı,  N = Σ n_g,  π_g = n_g / N
    q_g  = π_g^(1−α) / Σ_h π_h^(1−α)                      (hedef grup dağılımı; α=0.5 → √π_g normalize)
    w_g  = q_g / π_g                                       (kayıt ağırlığı; Σ_i w_{g(i)} / N = 1)
    E09:  L(B) = (1/|B|) Σ_{i∈B} w_{g(i)} |ŷ_i − y_i|      (batch içinde Σw ile yeniden normalleştirme YOK)
    E10:  her epoch N çekim, yerine koyarak, P(i) = q_{g(i)} / n_{g(i)};  loss = ağırlıksız L1 (E01 ile aynı)

Güvenceler:
* Tüm büyüklükler YALNIZCA train_idx'ten (split == "train", fold 1–8) hesaplanır; başka satır gelirse ValueError.
* Validation/test satırlarına ağırlık 0 verilir ve örnekleyici yalnız train_idx evreninden çeker.
* Bu modül etkin değilken (config'te anahtar yoksa) train.py E01 kod yolunu değiştirmeden kullanır.
"""
from __future__ import annotations

import hashlib

import numpy as np

import data as D

BINS = [18, 30, 40, 50, 60, 70, 80, 90]
GROUPS = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80-89"]
TRAIN_FOLDS = set(range(1, 9))


def group_codes(ages, bins=BINS) -> np.ndarray:
    """Sol-kapalı gruplar: [18,30) → 0 … [80,90) → 6. Aralık dışı yaş → ValueError."""
    a = np.asarray(ages, dtype=np.float64)
    if (a < bins[0]).any() or (a >= bins[-1]).any() or not np.isfinite(a).all():
        raise ValueError("Yaş grup aralığının dışında")
    return np.searchsorted(np.asarray(bins, dtype=np.float64), a, side="right") - 1


def require_train_only(meta, idx) -> None:
    idx = np.asarray(idx, dtype=np.int64)
    if len(idx) == 0:
        raise ValueError("Boş train_idx")
    if set(meta.split.values[idx]) != {"train"} or not set(meta.strat_fold.values[idx]) <= TRAIN_FOLDS:
        raise ValueError("Yaş dengeleme büyüklükleri yalnızca train (fold 1–8) satırlarından hesaplanabilir")
    if len(np.unique(idx)) != len(idx):
        raise ValueError("train_idx tekrar içeriyor")


def fit_balance(meta, train_idx, alpha: float = 0.5, bins=BINS) -> dict:
    """Hedef dağılım q, ağırlık w ve kayıt örnekleme olasılıkları — yalnızca train_idx'ten."""
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha (0, 1] aralığında olmalı")
    if list(bins) != BINS:
        raise ValueError("Yaş grupları protokoldeki sabit gruplar olmalı")
    require_train_only(meta, train_idx)
    idx = np.asarray(train_idx, dtype=np.int64)
    g = group_codes(meta.age.values[idx], bins)
    n = np.bincount(g, minlength=len(GROUPS)).astype(np.int64)
    if (n == 0).any():
        raise ValueError("Boş yaş grubu")
    pi = n / n.sum()
    q = pi ** (1.0 - alpha); q = q / q.sum()
    w = q / pi
    return {"alpha": float(alpha), "bins": list(bins), "groups": GROUPS, "n_train": int(n.sum()),
            "n_g": n.tolist(), "pi_g": pi.tolist(), "q_g": q.tolist(), "w_g": w.tolist(),
            "kish_ess": float((n * w).sum() ** 2 / (n * w ** 2).sum()), "w_max_over_min": float(w.max() / w.min()),
            "train_idx_sha1": hashlib.sha1(np.sort(idx).tobytes()).hexdigest(),
            "fit_on": "train_idx (split=train, fold 1-8)"}


def record_weights(meta, train_idx, bal: dict) -> np.ndarray:
    """Kohort boyunda vektör: train kayıtlarına w_g, diğer tüm satırlara 0 (kullanılmaz)."""
    require_train_only(meta, train_idx)
    idx = np.asarray(train_idx, dtype=np.int64)
    out = np.zeros(len(meta), dtype=np.float32)
    out[idx] = np.asarray(bal["w_g"], dtype=np.float32)[group_codes(meta.age.values[idx], bal["bins"])]
    return out


def record_probs(meta, train_idx, bal: dict) -> np.ndarray:
    """train_idx sırasıyla hizalı P(i) = q_g / n_g (toplam 1)."""
    require_train_only(meta, train_idx)
    idx = np.asarray(train_idx, dtype=np.int64)
    g = group_codes(meta.age.values[idx], bal["bins"])
    p = np.asarray(bal["q_g"])[g] / np.asarray(bal["n_g"])[g]
    return p / p.sum()


def weighted_l1(pred, target, w):
    """(1/|B|) Σ w_i |ŷ_i − y_i| — torch tensörleri. w ≡ 1 iken F.l1_loss ile aynı değer."""
    return (w * (pred - target).abs()).mean()


class AgeBalancedBatchIterator:
    """E10 train örnekleyicisi. BatchIterator ile aynı arayüz (x, y, idx); yalnız train için.
    Epoch başına N = len(train_idx) çekim, yerine koyarak, P(i) = q_g/n_g; rng = default_rng(seed) (sabit)."""

    def __init__(self, store, idx, stats, window, scheme, batch_size, bal: dict, seed: int):
        self.store, self.idx, self.stats = store, np.asarray(idx, dtype=np.int64), stats
        self.window, self.scheme, self.bs = window, scheme, batch_size
        self.p = record_probs(store.meta, self.idx, bal)
        self.rng = np.random.default_rng(seed)
        self.y = store.meta.age.values.astype(np.float32)
        self._g = group_codes(store.meta.age.values[self.idx], bal["bins"])
        self._pid = store.meta.patient_id.values[self.idx]
        self.epoch_log: list[dict] = []

    def __len__(self):
        return int(np.ceil(len(self.idx) / self.bs))

    def __iter__(self):
        draw = self.rng.choice(len(self.idx), size=len(self.idx), replace=True, p=self.p)
        b_all = self.idx[draw]
        cnt_rec = np.bincount(draw, minlength=len(self.idx))
        pid_cnt = {}
        for p_, c in zip(self._pid, cnt_rec):
            pid_cnt[p_] = pid_cnt.get(p_, 0) + int(c)
        pc = np.fromiter(pid_cnt.values(), dtype=np.int64)
        self.epoch_log.append({
            "draw_sha1": hashlib.sha1(b_all.tobytes()).hexdigest(),
            "n_draws": int(len(draw)), "unique_records": int((cnt_rec > 0).sum()),
            "max_draws_per_record": int(cnt_rec.max()), "unique_patients": int((pc > 0).sum()),
            "max_draws_per_patient": int(pc.max()),
            **{f"draws_{g}": int(c) for g, c in zip(GROUPS, np.bincount(self._g[draw], minlength=len(GROUPS)))}})
        for k in range(0, len(b_all), self.bs):
            b = b_all[k:k + self.bs]
            x = D.normalize(self.store.get(b, self.window), self.scheme, self.stats)
            yield np.ascontiguousarray(x.transpose(0, 2, 1)), self.y[b], b
