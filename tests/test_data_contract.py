"""Veri sözleşmesi testleri: işlenmiş veri, kapsam kuralları, kırpma ve normalizasyon.
Çalıştırma:  python -m pytest -q tests
Testler hiçbir dosyayı değiştirmez; test kümesinden istatistik hesaplamaz."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import data as D  # noqa: E402
import preprocess as pp  # noqa: E402

P = os.path.join(ROOT, "data", "processed")


@pytest.fixture(scope="module")
def bundle():
    return D.load_processed(P)


def test_shapes_and_alignment(bundle):
    X, md, _ = bundle
    y = np.load(os.path.join(P, "y_age.npy"))
    assert X.shape == (21353, 1000, 12) and X.dtype == np.float32
    assert len(y) == len(md) == len(X)
    assert np.array_equal(y, md.age.values.astype(np.float32))
    assert md.age.between(18, 89).all()


def test_memmap_is_readonly(bundle):
    X, _, _ = bundle
    assert isinstance(X, np.memmap) and not X.flags.writeable


def test_crop_window_shape_and_no_copy(bundle):
    X, _, _ = bundle
    v = X[:, D.WINDOWS["crop8s"], :]
    assert v.shape == (len(X), 800, 12)
    assert np.shares_memory(v, X)  # görünüm; disk/RAM kopyası yok
    assert np.array_equal(np.asarray(X[5, 100:900]), np.asarray(v[5]))


def test_no_patient_leakage(bundle):
    _, md, _ = bundle
    assert (md.groupby("patient_id").split.nunique() == 1).all()
    assert set(md[md.split == "test"].strat_fold) == {10}
    assert set(md[md.split == "val"].strat_fold) == {9}
    assert set(md[md.split == "train"].strat_fold) == set(range(1, 9))


def test_exclusions_disjoint(bundle):
    _, md, _ = bundle
    ex = pd.read_csv(os.path.join(P, "exclusion_log.csv"))
    assert not set(ex.ecg_id) & set(md.index)
    assert len(ex) + len(md) == 21799


def test_norm_stats_learned_from_train_only(bundle):
    X, md, stats = bundle
    train_rows = md.row[md.split == "train"].values
    assert stats["n_train_records"] == len(train_rows)
    re = D.fit_norm_stats(X, md, train_rows, window="full")
    np.testing.assert_allclose(re["per_lead_mean"], stats["per_lead_mean"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(re["per_lead_std"], stats["per_lead_std"], rtol=1e-9)
    assert abs(re["global_std"] - stats["global_std"]) < 1e-9


@pytest.mark.parametrize("split", ["val", "test"])
def test_fit_refuses_non_train_rows(bundle, split):
    X, md, _ = bundle
    rows = md.row[md.split == split].values[:10]
    with pytest.raises(ValueError):
        D.fit_norm_stats(X, md, rows)
    mixed = np.r_[md.row[md.split == "train"].values[:10], rows]
    with pytest.raises(ValueError):
        D.fit_norm_stats(X, md, mixed)


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("scheme", ["per_lead_dataset", "global", "none"])
def test_val_test_use_train_stats(bundle, split, scheme):
    X, md, stats = bundle
    rows = md.row[md.split == split].values[:64]
    raw = np.asarray(X[np.sort(rows), 100:900, :], dtype=np.float32)
    got = D.get_batch(X, np.sort(rows), window="crop8s", scheme=scheme, stats=stats)
    if scheme == "per_lead_dataset":
        exp = (raw - np.float32(stats["per_lead_mean"])) / np.float32(stats["per_lead_std"])
    elif scheme == "global":
        exp = (raw - np.float32(stats["global_mean"])) / np.float32(stats["global_std"])
    else:
        exp = raw
    np.testing.assert_allclose(got, exp, rtol=1e-6, atol=1e-6)
    # preprocess.apply_normalization ile aynı tanım
    np.testing.assert_allclose(got, pp.apply_normalization(raw, scheme, stats), rtol=1e-6, atol=1e-6)


def test_get_batch_preserves_requested_order(bundle):
    X, _, stats = bundle
    rows = np.array([500, 3, 20000, 77])
    b = D.get_batch(X, rows, window="full", scheme="none", stats=stats)
    for k, r in enumerate(rows):
        assert np.array_equal(b[k], np.asarray(X[r]))


def test_scope_pacing_rules(bundle):
    _, md, _ = bundle
    sc = D.analysis_scope(md)
    assert not (sc.use_train & sc.pacing_any).any()
    assert not (sc.use_val & sc.pacing_any).any()
    assert sc.use_test.sum() == (md.split == "test").sum()       # test kümesi küçültülmez
    assert len(sc) == len(md)                                    # metadata'dan kayıt silinmez
    assert (sc.pacing_any >= md.flag_pacemaker.astype(bool)).all()


def test_torch_dataset_item(bundle):
    torch = pytest.importorskip("torch")
    X, md, stats = bundle
    ds = D.ECGAgeDataset(X, md, md.row[md.split == "train"].values[:4], stats)
    x, y = ds[0]
    assert tuple(x.shape) == (12, 800) and x.dtype == torch.float32
    assert float(y) == float(md.age.iloc[ds.rows[0]])
