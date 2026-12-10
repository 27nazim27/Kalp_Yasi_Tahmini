"""v2 kohortu ve birincil modelleme veri sözleşmesi testleri. Dosya değiştirmez; test fold'undan istatistik öğrenmez."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import wfdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import data as D  # noqa: E402
import ecg_audit as ea  # noqa: E402
import preprocess as pp  # noqa: E402
import train as T  # noqa: E402

P1 = os.path.join(ROOT, "data", "processed")
P2 = os.path.join(P1, "v2")


@pytest.fixture(scope="module")
def store():
    return D.ECGStore()


def test_v1_files_unchanged():
    man = pd.read_csv(os.path.join(P1, "processed_manifest_sha256.csv"))
    for f, h in zip(man.file, man.sha256):
        assert ea.file_sha256(os.path.join(P1, f)) == h, f


def test_v2_manifest():
    man = pd.read_csv(os.path.join(P2, "manifest_v2_sha256.csv"))
    for f, h in zip(man.file, man.sha256):
        assert ea.file_sha256(os.path.join(P2, f)) == h, f


def test_reinstatement_decisions():
    rv = pd.read_csv(os.path.join(P2, "technical_review_v2.csv"), index_col="ecg_id")
    assert sorted(rv.index) == [2166, 2525, 6965, 12591, 18767]
    assert sorted(rv.index[rv.karar == "reinstated"]) == [2166, 2525, 6965, 12591]
    assert list(rv.index[rv.karar == "excluded"]) == [18767]
    ex2 = pd.read_csv(os.path.join(P2, "exclusion_log_v2.csv"), index_col="ecg_id")
    assert (ex2.v2_decision == "reinstated").sum() == 4 and (ex2.v2_decision == "excluded").sum() == 442
    assert ex2.v2_rationale.notna().all()


def test_supplement_reproducible_from_raw(store):
    cfg = pp.PreprocessConfig(**json.load(open(os.path.join(P1, "preprocess_config.json"), encoding="utf-8")))
    sos = pp.design_bandpass(cfg)
    raw = pd.read_csv(os.path.join(ROOT, "data", "ptbxl", "ptbxl_database.csv"), index_col="ecg_id")
    sup = store.meta[store.meta.source == "supplement"]
    assert len(sup) == 4
    for e, r in sup.iterrows():
        ref = pp.bandpass(wfdb.rdsamp(os.path.join(ROOT, "data", "ptbxl", raw.loc[e, "filename_lr"]))[0], sos, cfg)
        assert np.array_equal(ref.astype(np.float32), np.asarray(store.X_sup[r.src_row]))
        assert np.array_equal(store.get([r.idx], "full")[0], np.asarray(store.X_sup[r.src_row]))


def test_store_matches_v1_rows(store):
    main = store.meta[store.meta.source == "main"].sample(50, random_state=0)
    for _, r in main.iterrows():
        assert np.array_equal(store.get([r.idx], "full")[0], np.asarray(store.X_main[r.src_row]))
    assert store.get(store.meta.idx.values[:7], "crop8s").shape == (7, 800, 12)


def test_counts_and_patient_split(store):
    m = store.meta
    assert len(m) == 21357 and m.index.is_unique
    assert (m.groupby("patient_id").split.nunique() == 1).all()
    assert set(m.strat_fold[m.split == "test"]) == {10} and set(m.strat_fold[m.split == "val"]) == {9}


def test_pacing_classes(store):
    m = store.meta
    assert set(m.pacing_class) == {"definite", "possible", "none"}
    assert (m.pacing_class[m.pm_scp_code] == "definite").all()
    assert (m.pacing_class[m.pm_explicit_text] == "definite").all()
    assert (m.pacing_class == "possible").sum() == 5


@pytest.mark.parametrize("policy,dropped", [("exclude_definite", {"definite"}),
                                            ("exclude_definite_and_possible", {"definite", "possible"}),
                                            ("include_all", set())])
def test_scope_policies(store, policy, dropped):
    sc = D.scope_v2(store.meta, policy)
    for col in ("use_train", "use_val"):
        assert not set(sc.pacing_class[sc[col]]) & dropped
    assert sc.use_test.sum() == (store.meta.split == "test").sum()


def test_norm_fit_v2_refuses_outside_scope(store):
    sc = D.scope_v2(store.meta, "exclude_definite")
    tr = store.meta.idx.values[sc.use_train.values]
    pace_train = store.meta.idx.values[((store.meta.split == "train") & (store.meta.pacing_class == "definite")).values]
    test = store.meta.idx.values[(store.meta.split == "test").values][:5]
    val = store.meta.idx.values[sc.use_val.values][:5]
    for bad in (pace_train[:5], test, val, np.r_[tr[:5], test]):
        with pytest.raises(ValueError):
            D.fit_norm_stats_v2(store, bad, sc)


def test_all_phase3_configs_valid():
    for f in os.listdir(os.path.join(ROOT, "configs", "experiments")):
        cfg = T.load_config(f[:-5])
        assert cfg["training"]["batch_size"] == 256
        assert cfg["evaluation"]["test_evaluation_unlocked"] is False


def test_build_splits_has_no_test(store):
    sp = T.build_splits(T.load_config("E01_primary"), store)
    assert set(sp) == {"scope", "train_idx", "val_idx"}
    assert not set(store.meta.split.values[np.r_[sp["train_idx"], sp["val_idx"]]]) & {"test"}


def test_training_requires_confirmation():
    with pytest.raises(SystemExit):
        T.main(["--experiment", "E01_primary"])
    with pytest.raises(SystemExit):
        T.main(["--experiment", "E07_norm_only", "--confirm-training"])


def test_12591_excluded_from_primary_kept_for_sensitivity(store):
    e01 = T.load_config("E01_primary"); e08 = T.load_config("E08_sens_include_12591")
    assert "12591" in e01["data"]["excluded_ecg_ids"] and e08["data"]["excluded_ecg_ids"] == {}
    i12591 = int(store.meta.loc[12591, "idx"])
    sp1, sp8 = T.build_splits(e01, store), T.build_splits(e08, store)
    assert i12591 not in sp1["train_idx"] and i12591 in sp8["train_idx"]
    assert len(sp8["train_idx"]) - len(sp1["train_idx"]) == 1
    for e in (2166, 2525, 6965):                      # diğer geri alınanlar birincil kapsamda
        assert int(store.meta.loc[e, "idx"]) in sp1["train_idx"]
    assert 12591 in store.meta.index                  # kayıt silinmedi


def test_cannot_exclude_test_records(store):
    t = int(store.meta.index[store.meta.split == "test"][0])
    with pytest.raises(ValueError):
        D.scope_v2(store.meta, "exclude_definite", exclude_ids=[t])
