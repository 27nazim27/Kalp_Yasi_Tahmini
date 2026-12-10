"""OOF planı ve kalibrasyon modülü testleri. Dosya değiştirmez; test fold'una erişmez."""
import glob
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import calibration as C  # noqa: E402
import data as D  # noqa: E402
import oof as O  # noqa: E402
import train as T  # noqa: E402


@pytest.fixture(scope="module")
def store():
    return D.ECGStore()


@pytest.fixture(scope="module")
def plan(store):
    return O.build_plan(store, T.load_config("E01_primary"))


def test_plan_patient_safe_and_complete(store, plan):
    M = store.meta; pid = M.patient_id.values
    held_all = []
    for k, rd in plan["rounds"].items():
        tr, mo, he = rd["train"], rd["monitor"], rd["heldout"]
        assert not set(pid[he]) & (set(pid[tr]) | set(pid[mo]))
        assert not set(pid[tr]) & set(pid[mo])
        assert set(M.strat_fold.values[he]) == {k}
        assert k not in set(M.strat_fold.values[np.r_[tr, mo]])
        assert not {9, 10} & set(M.strat_fold.values[np.r_[tr, mo, he]])
        held_all.append(he)
    held_all = np.concatenate(held_all)
    assert len(held_all) == len(np.unique(held_all)) == len(plan["scope_train"])


def test_plan_excludes_12591_and_definite_pacing(store, plan):
    M = store.meta
    assert int(M.loc[12591, "idx"]) not in set(plan["scope_train"])
    assert not (M.pacing_class.values[plan["scope_train"]] == "definite").any()


def test_plan_deterministic(store):
    p1 = O.build_plan(store, T.load_config("E01_primary"))
    p2 = O.build_plan(store, T.load_config("E01_primary"))
    for k in O.OOF_FOLDS:
        assert np.array_equal(p1["rounds"][k]["monitor"], p2["rounds"][k]["monitor"])


def test_oof_requires_confirmation():
    with pytest.raises(SystemExit):
        O.main([])


@pytest.mark.parametrize("split", ["val", "test"])
def test_calibration_refuses_non_train(store, split):
    ids = store.meta.index[store.meta.split == split][:50].values
    with pytest.raises(ValueError):
        C.fit_linear(np.arange(50.0), np.arange(50.0), ids, store.meta)
    with pytest.raises(ValueError):
        C.fit_isotonic(np.arange(50.0), np.arange(50.0), ids, store.meta)


def test_linear_recovers_coefficients(store):
    ids = store.meta.index[store.meta.split == "train"][:500].values
    p = np.random.default_rng(0).uniform(20, 85, 500)
    c = C.fit_linear(p, 3.0 + 0.9 * p, ids, store.meta)
    assert abs(c["a"] - 3.0) < 1e-8 and abs(c["b"] - 0.9) < 1e-10
    assert np.allclose(C.apply_linear(p, c), 3.0 + 0.9 * p)


def test_isotonic_monotone_and_clipped(store):
    ids = store.meta.index[store.meta.split == "train"][:300].values
    rng = np.random.default_rng(1); p = rng.uniform(20, 85, 300); y = p + rng.normal(0, 5, 300)
    c = C.fit_isotonic(p, y, ids, store.meta)
    q = C.apply_isotonic(np.linspace(0, 120, 500), c)
    assert np.all(np.diff(q) >= -1e-12) and q.min() >= min(c["y"]) and q.max() <= max(c["y"])


def test_saved_oof_outputs_verified(store):
    coef_p = os.path.join(ROOT, "reports", "calibration", "oof", "kalibrasyon_katsayilari.json")
    if not os.path.exists(coef_p):
        pytest.skip("OOF analizi henüz çalıştırılmadı")
    coef = json.load(open(coef_p, encoding="utf-8"))
    oof, ver = C.verify_oof(os.path.join(ROOT, coef["source"]), store)
    assert len(oof) == coef["n_oof"] and all(ver["global"].values())
    assert set(store.meta.loc[oof.ecg_id, "split"]) == {"train"}
    assert not glob.glob(os.path.join(ROOT, coef["source"], "fold*", "*.pt"))
