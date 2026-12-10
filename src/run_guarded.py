"""
run_guarded.py
==============
train.py'yi fold 10 erişim bekçisiyle çalıştırır (davranışı değiştirmez, yalnız denetler):

* ECGStore.get her çağrıda istenen satırların split/fold'unu kontrol eder; test (fold 10) satırı istenirse
  sinyal okunmadan RuntimeError ile durur.
* Okunan benzersiz satırların özeti (split ve fold kümeleri) çalıştırma klasörüne `guard_report.json` olarak yazılır.

    python src/run_guarded.py --experiment E09_age_weighted_loss --seed 42 --confirm-training
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
import train as T  # noqa: E402

_seen: set[int] = set()
_orig_get = D.ECGStore.get


def _guarded_get(self, idx, window=D.PRIMARY_WINDOW):
    idx = np.asarray(idx, dtype=np.int64)
    if (self.meta.split.values[idx] == "test").any() or (self.meta.strat_fold.values[idx] == 10).any():
        raise RuntimeError("BEKÇİ: fold 10 / test sinyali okunmak istendi — durduruldu")
    _seen.update(np.unique(idx).tolist())
    return _orig_get(self, idx, window)


def main(argv=None):
    D.ECGStore.get = _guarded_get
    run_dir = {}
    orig_train = T.train

    def _train(cfg, seed):
        rd = orig_train(cfg, seed)
        run_dir["path"] = rd
        return rd
    T.train = _train
    rc = T.main(argv)
    if "path" in run_dir:
        meta = D.ECGStore().meta
        seen = np.fromiter(_seen, dtype=np.int64)
        rep = {"rows_read": int(len(seen)), "splits_read": sorted(set(meta.split.values[seen])),
               "folds_read": sorted(int(f) for f in set(meta.strat_fold.values[seen])),
               "test_rows_read": int((meta.split.values[seen] == "test").sum())}
        json.dump(rep, open(os.path.join(run_dir["path"], "guard_report.json"), "w"), indent=1)
        print("BEKÇİ:", rep)
    return rc


if __name__ == "__main__":
    sys.exit(main())
