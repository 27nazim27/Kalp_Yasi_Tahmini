"""final_evaluate.py güvenlik ve metrik testleri.
Fold 10'a hiç erişmez. Gerçek metadata'yı ayrıştıran tek test `test_load_meta_val_has_no_test_rows`'tur (metadata'yı parça parça
ayrıştırır); metadata'ya dokunulmaması gereken görevlerde `-k "not load_meta"` ile hariç tutulur. Diğer testler sentetik veri,
geçici klasörler veya yalnız run/protokol dosyaları kullanır."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import final_evaluate as F  # noqa: E402


# ----------------------------------------------------------------------------- metrikler
def test_group_codes_out_of_range_is_minus_one():
    assert F.group_codes([17, 18, 29.5, 30, 89.9, 90, np.nan]).tolist() == [-1, 0, 0, 1, 6, -1, -1]


def test_wmetrics_matches_direct_formulas():
    rng = np.random.default_rng(0)
    y = rng.uniform(18, 89.9, 500); p = y * 0.7 + 18 + rng.normal(0, 7, 500)
    pid = rng.integers(0, 300, 500); _, inv = np.unique(pid, return_inverse=True); k = np.bincount(inv).astype(float)
    m = {kk: v[0] for kk, v in F.wmetrics(np.ones((1, 500)), y, p, F.group_codes(y), inv, k).items()}
    r = p - y
    assert np.isclose(m["MAE"], np.abs(r).mean()) and np.isclose(m["RMSE"], np.sqrt((r ** 2).mean()))
    assert np.isclose(m["bias"], r.mean()) and np.isclose(m["pearson_r"], np.corrcoef(y, p)[0, 1])
    b, a = np.polyfit(y, p, 1)
    assert np.isclose(m["eğim_tahmin~yaş"], b) and np.isclose(m["kesişim_tahmin~yaş"], a)
    assert np.isclose(m["eğim_residual~yaş"], np.polyfit(y, r, 1)[0])
    g = F.group_codes(y)
    gm = [np.abs(r[g == j]).mean() for j in range(7)]
    assert np.isclose(m["makro_MAE"], np.mean(gm)) and np.isclose(m["en_kötü_grup_MAE"], max(gm))
    pm = [np.abs(r[inv == j]).mean() for j in range(len(k))]
    assert np.isclose(m["hasta_düzeyi_MAE"], np.mean(pm))


def test_wmetrics_bootstrap_weights_equal_duplication():
    rng = np.random.default_rng(1)
    y = rng.uniform(18, 89.9, 50); p = y + rng.normal(0, 5, 50)
    inv = np.arange(50); k = np.ones(50)
    w = rng.integers(0, 3, 50).astype(float); w[0] = 1
    a = F.wmetrics(w[None], y, p, F.group_codes(y), inv, k)["MAE"][0]
    rep = np.repeat(np.arange(50), w.astype(int))
    assert np.isclose(a, np.abs(p[rep] - y[rep]).mean())


def _synthetic(n=400, seed=5):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ecg_id": np.arange(n), "patient_id": rng.integers(0, 300, n), "age": rng.uniform(18, 89.9, n),
                       "sex": rng.integers(0, 2, n), "pacing_class": rng.choice(["none", "possible", "definite"], n, p=[.9, .02, .08]),
                       "norm_100": rng.random(n) < .4})
    preds = {(e, s): df.age.values * 0.75 + 15 + rng.normal(0, 7, n) for e in F.EXPERIMENTS for s in F.SEEDS}
    return df, preds


def test_evaluate_synthetic_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "N_BOOT", 200)
    df, preds = _synthetic()
    F.evaluate(df, preds, "sentetik", str(tmp_path), None)
    mb = pd.read_csv(tmp_path / "metrikler_model_bazli.csv")
    ens = np.mean([preds[("E01", s)] for s in F.SEEDS], 0)
    assert np.isclose(mb[(mb.tahmin_seti == "E01_ensemble") & (mb.metrik == "MAE")].değer.item(), np.abs(ens - df.age).mean())
    assert "bootstrap_geçersiz" in mb.columns and (mb.bootstrap_geçersiz == 0).all()
    e3 = pd.read_csv(tmp_path / "metrikler_deney_3seed.csv")
    man = np.mean([mb[(mb.tahmin_seti == f"E01_s{s}") & (mb.metrik == "makro_MAE")].değer.item() for s in F.SEEDS])
    assert np.isclose(e3[(e3.deney == "E01") & (e3.metrik == "makro_MAE")]["3seed_ort"].item(), man)
    sub = pd.read_csv(tmp_path / "alt_grup_metrikleri.csv")
    assert set(sub[sub.alt_grup == "sex"].etiket) == {"erkek (0)", "kadın (1)"}


def test_evaluate_paired_bootstrap_identical_models_zero(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "N_BOOT", 200)
    df, preds = _synthetic()
    for s in F.SEEDS:
        preds[("E09", s)] = preds[("E01", s)]
    F.evaluate(df, preds, "eşleştirme", str(tmp_path), None)
    c = pd.read_csv(tmp_path / "karsilastirmalar.csv"); z = c[c["karşılaştırma"] == "E09−E01"]
    assert (z[["Δ_3seed_ort", "GA_alt", "GA_üst"]].abs().max() < 1e-12).all()


def test_evaluate_empty_group_nan_and_bootstrap_invalid_count(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "N_BOOT", 300)
    df, preds = _synthetic(n=300)
    df.loc[df.age >= 80, "age"] = 79.0                               # 80-89 boş
    keep = np.where(df.age < 30)[0][:1]                              # 18-29: tek kayıt → bazı bootstrap örneklerinde boş
    drop = np.where(df.age < 30)[0][1:]
    df = df.drop(index=drop).reset_index(drop=True)
    preds = {k: np.delete(v, drop) for k, v in preds.items()}
    F.evaluate(df, preds, "boş", str(tmp_path), None)
    mb = pd.read_csv(tmp_path / "metrikler_model_bazli.csv")
    assert np.isnan(mb[(mb.tahmin_seti == "E01_s42") & (mb.metrik == "makro_MAE")].değer.item())
    r = mb[(mb.tahmin_seti == "E01_s42") & (mb.metrik == "MAE 18-29")].iloc[0]
    assert 0 < r.bootstrap_geçersiz < 300                           # atlanan örnekler sayılıyor
    assert len(keep) == 1


# ----------------------------------------------------------------------------- SafeStore (sentetik diziler; gerçek veri yok)
@pytest.fixture
def fake_arrays(tmp_path):
    rng = np.random.default_rng(3)
    main = rng.normal(0, 0.3, (6, 1000, 12)).astype(np.float32)
    sup = rng.normal(0, 0.3, (2, 1000, 12)).astype(np.float32)
    main[4] = 0.0                                                    # tamamen sıfır satır
    main[5, 500, 3] = np.nan                                         # sonlu olmayan değer
    pm, ps = tmp_path / "main.npy", tmp_path / "sup.npy"
    np.save(pm, main); np.save(ps, sup)
    return {"main": str(pm), "supplement": str(ps)}, main, sup


def _meta(rows):
    return pd.DataFrame(rows, columns=["idx", "source", "src_row"])


def test_safestore_reads_correct_rows(fake_arrays):
    paths, main, sup = fake_arrays
    st = F.SafeStore(_meta([(10, "main", 2), (11, "supplement", 1), (12, "main", 0)]), x_paths=paths)
    out = st.get([11, 10, 12], "crop8s")
    assert np.array_equal(out[0], sup[1, 100:900]) and np.array_equal(out[1], main[2, 100:900])
    assert np.array_equal(out[2], main[0, 100:900]) and st.rows_read == {10, 11, 12}


@pytest.mark.parametrize("rows,msg", [
    ([(1, "main", 0), (2, "v3", 1)], "bilinmeyen"),                  # bilinmeyen source
    ([(1, "main", 0), (2, None, 1)], "source"),                      # boş source
    ([(1, "main", 0), (2, "main", 9)], "aralık dışı"),               # src_row dizinin dışında
    ([(1, "main", 0), (2, "main", -1)], "negatif"),
    ([(1, "main", 0), (2, "main", 1.5)], "tamsayı"),
    ([(1, "main", 0), (2, "main", None)], "boş"),
    ([(1, "main", 0), (1, "main", 1)], "tekrarlı"),                  # idx tekrarı
    ([(1, "main", 0), (2, "main", 0)], "birden fazla"),              # aynı kaynak satırı iki idx'e
])
def test_safestore_rejects_bad_metadata_before_reading(fake_arrays, rows, msg):
    paths, _, _ = fake_arrays
    with pytest.raises(F.SafeStoreError, match=msg):
        F.SafeStore(_meta(rows), x_paths=paths)


def test_safestore_rejects_missing_columns(fake_arrays):
    paths, _, _ = fake_arrays
    with pytest.raises(F.SafeStoreError, match="sütun"):
        F.SafeStore(pd.DataFrame({"idx": [1], "source": ["main"]}), x_paths=paths)


def test_safestore_refuses_unallowed_and_empty_requests(fake_arrays):
    paths, _, _ = fake_arrays
    st = F.SafeStore(_meta([(1, "main", 0)]), x_paths=paths)
    with pytest.raises(F.SafeStoreError, match="izin verilmeyen"):
        st.get([2], "crop8s")
    with pytest.raises(F.SafeStoreError, match="boş"):
        st.get([], "crop8s")
    assert st.rows_read == set()


def test_safestore_rejects_all_zero_and_nonfinite_rows(fake_arrays):
    paths, _, _ = fake_arrays
    st = F.SafeStore(_meta([(1, "main", 0), (2, "main", 4), (3, "main", 5)]), x_paths=paths)
    with pytest.raises(F.SafeStoreError, match="sıfır"):
        st.get([1, 2], "crop8s")
    with pytest.raises(F.SafeStoreError, match="sonlu"):
        st.get([1, 3], "crop8s")
    assert st.rows_read == set()                                     # başarısız istekler okundu sayılmaz


def test_safestore_detects_unfilled_rows(fake_arrays, monkeypatch):
    """Doldurma döngüsü bir kaynağı atlarsa (ör. ileride eklenen yeni kaynak) NaN-başlatılmış satır yakalanır."""
    paths, _, _ = fake_arrays
    st = F.SafeStore(_meta([(1, "main", 0), (2, "supplement", 0)]), x_paths=paths)
    monkeypatch.setattr(F, "SOURCES", ("main",))
    with pytest.raises(F.SafeStoreError, match="doldurulmadı"):
        st.get([1, 2], "crop8s")


def test_safestore_rejects_wrong_array_shape(tmp_path):
    p = tmp_path / "bad.npy"; np.save(p, np.zeros((3, 900, 12), np.float32))
    with pytest.raises(F.SafeStoreError, match="şekli"):
        F.SafeStore(_meta([(1, "main", 0)]), x_paths={"main": str(p), "supplement": str(p)})


# ----------------------------------------------------------------------------- erişim kuralları
def test_test_mode_requires_approval_note():
    with pytest.raises(SystemExit):
        F.main(["--confirm-test-access"])
    with pytest.raises(SystemExit):
        F.main(["--confirm-test-access", "--approval-note", "kısa"])


def test_test_mode_refuses_after_completion(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FINAL_OUT", str(tmp_path)); monkeypatch.setattr(F, "_active_evaluators", lambda: [])
    (tmp_path / "ACCESS_LOG.jsonl").write_text(json.dumps({"event": "completed"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="TAMAMLANMIŞ"):
        F.final_test("2026-12-01 kullanıcı onayı (test)", None)
    with pytest.raises(SystemExit, match="TAMAMLANMIŞ"):
        F.final_test("2026-12-01 kullanıcı onayı (test)", "teknik hata")   # gerekçe de tamamlanmışı açamaz


def test_test_mode_refuses_incomplete_without_rerun_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FINAL_OUT", str(tmp_path)); monkeypatch.setattr(F, "_active_evaluators", lambda: [])
    (tmp_path / "ACCESS_LOG.jsonl").write_text(json.dumps({"event": "access_started"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="tamamlanmamış"):
        F.final_test("2026-12-01 kullanıcı onayı (test)", None)


def test_test_mode_refuses_stale_running_lock_without_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FINAL_OUT", str(tmp_path)); monkeypatch.setattr(F, "_active_evaluators", lambda: [])
    (tmp_path / "RUNNING.lock").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="RUNNING.lock"):
        F.final_test("2026-12-01 kullanıcı onayı (test)", None)


def test_test_mode_refuses_when_other_evaluator_active(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "FINAL_OUT", str(tmp_path)); monkeypatch.setattr(F, "_active_evaluators", lambda: [4242])
    with pytest.raises(SystemExit, match="Aktif"):
        F.final_test("2026-12-01 kullanıcı onayı (test)", "teknik hata")
    assert not (tmp_path / "ACCESS_LOG.jsonl").exists()


def test_active_evaluator_scan_runs():
    assert F._active_evaluators() == []                              # şu an çalışan test-modu süreci yok


# ----------------------------------------------------------------------------- kilit
def test_lock_verifies_without_metadata_bytes():
    F.verify_lock(verbose=False, skip_metadata_hash=True)


def test_lock_detects_change(tmp_path, monkeypatch):
    lock = json.load(open(F.LOCK, encoding="utf-8"))
    k = next(f for f in lock["sha256"] if f != F.META_KEY); lock["sha256"][k] = "0" * 64
    fake = tmp_path / "lock.json"; fake.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(F, "LOCK", str(fake))
    with pytest.raises(SystemExit, match="KİLİT"):
        F.verify_lock(verbose=False, skip_metadata_hash=True)


def test_lock_metadata_stat_change_detected(tmp_path, monkeypatch):
    lock = json.load(open(F.LOCK, encoding="utf-8"))
    lock["size_mtime_not_read"][F.META_KEY] = "1|1"
    fake = tmp_path / "lock.json"; fake.write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setattr(F, "LOCK", str(fake))
    with pytest.raises(SystemExit, match="metadata_v2"):
        F.verify_lock(verbose=False, skip_metadata_hash=True)


def test_create_lock_refuses_overwrite():
    with pytest.raises(SystemExit, match="arşivlenmeli"):
        F.main(["--create-lock", "--carry-metadata-hash-from", F.LOCK])


def test_lock_covers_expected_files():
    lock = json.load(open(F.LOCK, encoding="utf-8"))
    files = set(lock["sha256"])
    assert sum(f.startswith("runs/") for f in files) == 63
    assert {f"reports/final_evaluation_protocol/{p}" for p in F.PROTOCOL_FILES} <= files
    assert {f"reports/final_evaluation_protocol/rehearsal_fold9/{p}" for p in F.REHEARSAL_FILES} <= files
    assert {"src/final_evaluate.py", F.META_KEY} <= files and F.META_KEY in lock["size_mtime_not_read"]
    assert lock["metadata_hash_provenance"]["yöntem"].startswith("önceki kilitten aktarıldı")


def test_final_output_dir_absent_before_opening():
    d = os.path.join(F.ROOT, "reports", "final_evaluation")
    if os.path.exists(os.path.join(d, "ACCESS_LOG.jsonl")):
        pytest.skip("test erişimi başlamış — bu ön-açılış testi artık geçerli değil")
    assert not os.path.exists(d)


# ----------------------------------------------------------------------------- gerçek metadata (yalnız izinli görevlerde)
def test_load_meta_val_has_no_test_rows():
    m = F.load_meta({"val"})
    assert "test" not in set(m.split) and 10 not in set(m.strat_fold)
