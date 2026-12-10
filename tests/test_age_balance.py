"""E09/E10 yaş dengeleme bileşenleri + E01 regresyon testleri. Fold 10 sinyali okunmaz (test split'i yalnız sentetik tabloda)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import age_balance as AB  # noqa: E402
import data as D  # noqa: E402
import train as T  # noqa: E402

ROOT = D.PROJECT_ROOT
E01_RUN = os.path.join(ROOT, "runs", "E01_primary", "seed42_20261130_180543")
# Analiz aşamasında (yalnız train) hesaplanan değerler: reports/age_bias_analysis/a3_agirlik_ornekleme_onhesap_TRAIN.csv
W_EXPECTED = [1.6133, 1.4763, 1.1440, 0.8466, 0.7788, 0.9046, 1.1837]
N_EXPECTED = [983, 1174, 1955, 3570, 4218, 3127, 1826]


@pytest.fixture(scope="module")
def store():
    return D.ECGStore()


@pytest.fixture(scope="module")
def splits(store):
    return T.build_splits(T.load_config("E01_primary"), store)


@pytest.fixture(scope="module")
def bal(store, splits):
    return AB.fit_balance(store.meta, splits["train_idx"], 0.5)


class FakeStore:
    """Sinyal okumayan sahte depo (örnekleyici istatistikleri için)."""
    def __init__(self, meta):
        self.meta = meta
        self.calls = []

    def get(self, idx, window=D.PRIMARY_WINDOW):
        self.calls.append(np.asarray(idx))
        return np.zeros((len(idx), 800, 12), np.float32)


def _stats():
    return {"per_lead_mean": [0.0] * 12, "per_lead_std": [1.0] * 12, "global_mean": 0.0, "global_std": 1.0}


# ----------------------------------------------------------------------------- ağırlık / hedef dağılım
def test_group_codes_left_closed():
    assert AB.group_codes([18, 29.9, 30, 89, 89.9]).tolist() == [0, 0, 1, 6, 6]
    for bad in ([17.9], [90], [np.nan]):
        with pytest.raises(ValueError):
            AB.group_codes(bad)


def test_fit_balance_matches_preregistered_values(bal):
    assert bal["n_g"] == N_EXPECTED
    np.testing.assert_allclose(bal["w_g"], W_EXPECTED, atol=1e-4)
    pi, q, w = map(np.asarray, (bal["pi_g"], bal["q_g"], bal["w_g"]))
    np.testing.assert_allclose(q, np.sqrt(pi) / np.sqrt(pi).sum(), rtol=1e-12)     # karekök hedef
    np.testing.assert_allclose((pi * w).sum(), 1.0, rtol=1e-12)                    # train ort. ağırlık = 1
    assert abs(bal["w_max_over_min"] - 2.0715) < 1e-3 and abs(bal["kish_ess"] - 15858.3) < 0.5


def test_record_weights_train_only(store, splits, bal):
    w = AB.record_weights(store.meta, splits["train_idx"], bal)
    assert np.isclose(w[splits["train_idx"]].mean(), 1.0, atol=1e-5)
    mask = np.ones(len(w), bool); mask[splits["train_idx"]] = False
    assert (w[mask] == 0).all()                                    # val/test/kapsam dışı: 0


def test_fit_refuses_val_rows(store, splits):
    with pytest.raises(ValueError):
        AB.fit_balance(store.meta, splits["val_idx"][:50])
    mixed = np.r_[splits["train_idx"][:100], splits["val_idx"][:1]]
    with pytest.raises(ValueError):
        AB.fit_balance(store.meta, mixed)
    with pytest.raises(ValueError):
        AB.record_weights(store.meta, mixed, AB.fit_balance(store.meta, splits["train_idx"]))


def test_fit_refuses_test_rows_synthetic():
    meta = pd.DataFrame({"age": [30.0, 40, 50, 60, 70, 80, 20], "split": ["train"] * 6 + ["test"],
                         "strat_fold": [1, 2, 3, 4, 5, 6, 10], "patient_id": range(7)})
    with pytest.raises(ValueError):
        AB.fit_balance(meta, np.arange(7))


def test_fit_refuses_bad_params(store, splits):
    with pytest.raises(ValueError):
        AB.fit_balance(store.meta, splits["train_idx"], alpha=0.0)
    with pytest.raises(ValueError):
        AB.fit_balance(store.meta, splits["train_idx"], bins=[18, 40, 60, 90])
    with pytest.raises(ValueError):
        AB.fit_balance(store.meta, np.r_[splits["train_idx"][:5], splits["train_idx"][:5]])


def test_alpha_zero_limit_is_identity(store, splits):
    b = AB.fit_balance(store.meta, splits["train_idx"], alpha=1e-12)
    np.testing.assert_allclose(b["w_g"], 1.0, atol=1e-9)


# ----------------------------------------------------------------------------- ağırlıklı loss
def test_weighted_l1_formula_and_identity():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    p, y = torch.randn(256, generator=g) * 10 + 60, torch.randn(256, generator=g) * 10 + 60
    one = torch.ones(256)
    assert torch.equal(AB.weighted_l1(p, y, one), torch.nn.functional.l1_loss(p, y))
    w = torch.rand(256, generator=g) * 2
    manual = sum(float(w[i]) * abs(float(p[i] - y[i])) for i in range(256)) / 256
    assert abs(float(AB.weighted_l1(p, y, w)) - manual) < 1e-3


# ----------------------------------------------------------------------------- dengeli örnekleyici
def _sampler(store, splits, bal, seed):
    return AB.AgeBalancedBatchIterator(FakeStore(store.meta), splits["train_idx"], _stats(), "crop8s",
                                       "per_lead_dataset", 256, bal, seed)


def test_sampler_epoch_size_and_universe(store, splits, bal):
    it = _sampler(store, splits, bal, 42)
    draws = np.concatenate([b for _, _, b in it])
    assert len(draws) == len(splits["train_idx"]) and len(it) == 66
    assert np.isin(draws, splits["train_idx"]).all()
    assert set(store.meta.split.values[draws]) == {"train"}
    assert set(store.meta.strat_fold.values[draws]) <= set(range(1, 9))
    val_pat = set(store.meta.patient_id.values[splits["val_idx"]])
    assert not set(store.meta.patient_id.values[draws]) & val_pat


def test_sampler_deterministic_per_seed(store, splits, bal):
    def shas(seed, n=3):
        it = _sampler(store, splits, bal, seed)
        for _ in range(n):
            for _b in it:
                pass
        return [e["draw_sha1"] for e in it.epoch_log]
    a, b, c = shas(42), shas(42), shas(123)
    assert a == b and a != c and len(set(a)) == 3                  # aynı seed aynı; epochlar farklı


def test_sampler_matches_target_distribution(store, splits, bal):
    it = _sampler(store, splits, bal, 7)
    tot = np.zeros(7)
    for _ in range(20):
        for _b in it:
            pass
        tot += [it.epoch_log[-1][f"draws_{g}"] for g in AB.GROUPS]
    np.testing.assert_allclose(tot / tot.sum(), bal["q_g"], atol=0.004)


def test_sampler_record_probs_uniform_within_group(store, splits, bal):
    p = AB.record_probs(store.meta, splits["train_idx"], bal)
    g = AB.group_codes(store.meta.age.values[splits["train_idx"]])
    assert np.isclose(p.sum(), 1.0)
    for k in range(7):
        assert np.allclose(p[g == k], bal["q_g"][k] / bal["n_g"][k])


# ----------------------------------------------------------------------------- config & E01 regresyon
def test_balance_modes():
    assert T.balance_mode(T.load_config("E01_primary")) == "none"
    assert T.balance_mode(T.load_config("E09_age_weighted_loss")) == "weighted_loss"
    assert T.balance_mode(T.load_config("E10_age_balanced_sampling")) == "balanced_sampler"
    for e in ("E02_norm_none", "E03_norm_global", "E04_window_full", "E05_sens_possible_excluded",
              "E06_sens_pacing_included", "E08_sens_include_12591"):
        assert T.balance_mode(T.load_config(e)) == "none"


def test_e09_e10_change_only_their_key():
    e01 = T.load_config("E01_primary")
    for name, path in (("E09_age_weighted_loss", ("optim", "age_weighting")),
                       ("E10_age_balanced_sampling", ("training", "sampler"))):
        c = T.load_config(name)
        sec, key = path
        assert c[sec].pop(key)["alpha"] == 0.5
        c.pop("experiment"); e = {k: v for k, v in e01.items() if k != "experiment"}
        assert c == e, name                                        # başka hiçbir ayar farklı değil


def test_both_features_rejected():
    c = T.load_config("E09_age_weighted_loss")
    c["training"]["sampler"] = T.load_config("E10_age_balanced_sampling")["training"]["sampler"]
    with pytest.raises(AssertionError):
        T.validate_config(c)


def test_e01_config_unchanged_vs_saved_run():
    saved = json.load(open(os.path.join(E01_RUN, "config.json"), encoding="utf-8"))
    cur = T.load_config("E01_primary")
    assert "age_weighting" not in cur["optim"] and "sampler" not in cur["training"]
    assert cur["data"] == saved["data"] and cur["model"] == saved["model"] and cur["optim"] == saved["optim"]
    assert cur["training"] == saved["training"]


def test_e01_splits_unchanged_vs_saved_run(splits):
    assert np.array_equal(splits["train_idx"], np.load(os.path.join(E01_RUN, "train_idx.npy")))
    assert np.array_equal(splits["val_idx"], np.load(os.path.join(E01_RUN, "val_idx.npy")))


def test_e01_batch_order_unchanged(store, splits):
    """E01 train iteratörü: aynı seed → orijinal kodla aynı permütasyon (default_rng(seed).permutation)."""
    it = T.BatchIterator(FakeStore(store.meta), splits["train_idx"], _stats(), "crop8s", "per_lead_dataset", 256, True, 42)
    got = np.concatenate([b for _, _, b in it])
    exp = splits["train_idx"][np.random.default_rng(42).permutation(len(splits["train_idx"]))]
    assert np.array_equal(got, exp)


def test_dry_run_fold10_never_read(monkeypatch):
    pytest.importorskip("torch")
    seen = []
    orig = D.ECGStore.get

    def spy(self, idx, window=D.PRIMARY_WINDOW):
        idx = np.asarray(idx); seen.append(idx)
        assert not (self.meta.split.values[idx] == "test").any()
        return orig(self, idx, window)
    monkeypatch.setattr(D.ECGStore, "get", spy)
    rep = T.dry_run(T.load_config("E10_age_balanced_sampling"), 42)
    assert rep["sampler_draws_subset_of_train"] and rep["sampler_draws_split"] == ["train"]
    assert rep["optimizer_steps"] == 0 and rep["test_indices_built"] is False
    assert len(seen) > 0
