# EKG Yaş Analizi — Backend (Aşama 4: WFDB doğrulaması + E01 Ensemble tahmini, CPU)

Yerel FastAPI servisi. **Harici API, bulut servisi, telemetri veya üçüncü taraf entegrasyonu kullanmaz**; yalnızca
yerel ağ arayüzünde (127.0.0.1) çalışması amaçlanır. Tahmin bu sunucuda, CPU'da, tam float32 ile yapılır.

## Çalıştırma

```powershell
cd web\backend
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Frontend (`web/frontend`, `npm run dev`) `/api/*` isteklerini bu adrese iletir.

`.venv`, araştırma ortamını `--system-site-packages` ile paylaşır; böylece numpy, scipy ve wfdb sürümleri araştırmayla
aynıdır. Yalnızca geliştirme araçları (`ruff`, `mypy`) bu ortama ayrıca kurulmuştur.

## Uç noktalar

| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/health` | Servis, doğrulama ve model durumu (`model_loaded`, `inference_available`). |
| GET | `/model-info` | E01 Ensemble bilgisi (ikincil analiz etiketi), checkpoint SHA-256 doğrulaması, cihaz (CPU). |
| POST | `/validate` | `multipart/form-data`, alan adı `files`: bir `.hea` + bir `.dat`. Yalnız doğrulama sonucu döner. |
| POST | `/predict` | Aynı yükleme. Önce doğrulama; geçerse üç E01 modeli + ensemble ortalaması ve ham sinyal döner. Geçmezse `prediction: null`, model çalıştırılmaz. Model yoksa 503; tahmin hatasında sonuç üretilmez (500). |

Eğitim veya checkpoint değiştiren uç nokta yoktur. Yanıtlarda kişiye özel belirsizlik değeri, aralık, risk veya tanı alanı yoktur. `/docs` varsayılan olarak kapalıdır (`EKG_ENABLE_DOCS=1`).

## Doğrulama kuralları

| Kontrol | Sonuç türü | Dayanak |
|---|---|---|
| Başlık ayrıştırma, kayıt adı, veri dosyası eşleşmesi | Ret | WFDB biçim tutarlılığı |
| 100 Hz, 1000 örnek (10 s), 12 derivasyon, I…V6 sırası, mV | Ret | `src/preprocess.py` (TECH_SHAPE, TECH_MISSING_LEAD) |
| WFDB biçim 16, `.dat` boyutu = 12 × 1000 × 2 bayt | Ret | PTB-XL biçimi; başlık–veri tutarlılığı |
| NaN / sonsuz değer (`wfdb.rdsamp` ile, araştırmanın okuma yolu) | Ret | TECH_NAN_INF |
| Düz hat: std < 0,01 mV veya ≥ 1 s sabit (tamamen sıfır dahil) | Ret | `src/ecg_audit.py` TECH_FLAT_LEAD |
| Uzuv derivasyonu tutarlılığı (Einthoven/Goldberger artığı > 0,10) | **Uyarı** | Aşağıya bakın |
| Kırpılma (≥ 5 ardışık uç değer), genlik > 10 mV | Uyarı | Araştırmada yumuşak bayrak (kayıt dışlanmadı) |

Sinyal metrikleri, araştırmanın kendi `audit_record` fonksiyonuyla hesaplanır. Modül dosya yolundan, bayt kodu
yazılmadan ve SHA-256 doğrulamasından sonra yüklenir (`app/core/research.py`). Dosya değişirse servis "degraded"
durumuna geçer ve doğrulama yapmaz.

### Uzuv derivasyonu tutarlılığı: yalnızca uyarı (kullanıcı kararı, 2026-12-02)

v1 kohortunda bu ölçüt (artık > 0,10, ham 10 s) kesin dışlamaydı. v2 kohortunda ise bu nedenle dışlanan kayıtlar R1–R4
kurallarıyla yeniden incelendi. R3 ham 1–9 s artığı ≤ 0,1 koşulunu kullanıyor. R4'ün eşiği (filtreli artık ≤ 0,0183) veriler
görüldükten sonra belirlendi; bu nedenle ecg_id 12591 birincil analizden çıkarıldı. Web doğrulaması için tek ve kesin bir kural
bulunmadığından, kullanıcı kararıyla bu kontrol kalıcı olarak yalnızca **uyarı** verir; kaydı reddetmez.

## Tahmin katmanı (`app/services/inference.py`)

- Üç checkpoint (`best.pt`) ile `config.json` ve `norm_stats.json`, kilit dosyasındaki SHA-256 değerleriyle doğrulanır; ağırlıklar
  doğrulanan baytların kendisinden yüklenir. Yapılandırma E01 tanımıyla (resnet1d, crop8s, per_lead_dataset) uyuşmazsa yükleme reddedilir.
- Ön işleme yalnızca araştırma fonksiyonları çağrılarak yapılır: `wfdb.rdsamp` → `preprocess.bandpass` (tam 10 s) → float32 →
  `data.WINDOWS["crop8s"]` (1–9 s) → `data.normalize` (run'ın eğitim istatistikleri) → `models.build_model`. Web girdisi, araştırmanın
  `X_filtered_mv.npy` verisiyle fold 9'da bit düzeyinde aynıdır.
- Ensemble = üç tahminin aritmetik ortalaması (araştırmada ikincil analiz). Kalibrasyon yoktur.

### Doğrulama ölçütleri (fold 9, `scripts/verify_fold9_equivalence.py`, sonuç `verification/fold9_equivalence.json`)

| Ölçüt | Tolerans | Ölçülen en büyük fark (2104 kayıt) |
|---|---|---|
| A. Hesaplama doğruluğu: CPU float32 ↔ tam float32 GPU (TF32 kapalı) | ≤ 1e-4 yıl | 4,58e-5 (CPU float64 referansı: 1,89e-5) |
| B. Tarihsel uyum: CPU ↔ kayıtlı `val_predictions.csv` | ≤ 0,02 yıl | 0,01745 (tohum 42), 0,01132, 0,00850; ensemble 0,00835 |

B birebir eşdeğerlik değildir: kayıtlı tahminler eğitim sırasında GPU'da cuDNN TF32 açıkken ve 256'lık gruplarla üretilmiştir (bu yol
kayıtlı değerleri 5e-5 ile yeniden üretir). Fold 10 kullanılmaz.

## Güvenlik

- Toplam istek gövdesi en fazla 1 MB. Hem `Content-Length` başlığı hem gerçekte okunan bayt sayısı denetlenir.
- İstemcinin gönderdiği dosya adı hiçbir zaman dosya yolu olarak kullanılmaz. Yalnızca `<ad>.hea` / `<ad>.dat` kabul edilir;
  ad harf, rakam, `_` ve `-` içerebilir. Yol bileşeni, `..`, çift uzantı ve denetim karakterleri reddedilir.
- Başlık içinde başka bir dosyaya veya üst dizine başvuru reddedilir. Başlık dosyası ASCII metin değilse
  (uzantı sahteciliği) reddedilir.
- Dosyalar rastgele adlı geçici dizinde (`ekg-*`) işlenir ve sonuç ne olursa olsun `finally` bloğunda silinir.
  Starlette, 1 MB altındaki yüklemeleri bellekte tutar.
- Hata yanıtları genel mesajlardır; iç ayrıntı istemciye verilmez. Dosya içeriği günlüğe yazılmaz.
- CORS yalnızca `http://localhost:3000` (`EKG_CORS_ORIGINS`). Yanıtlarda `nosniff` ve `no-store` başlıkları bulunur.
- Kullanıcı hesabı, veritabanı veya kişisel veri alanı yoktur.

## Testler

```powershell
.venv\Scripts\ruff check . ; .venv\Scripts\ruff format --check . ; .venv\Scripts\mypy ; .venv\Scripts\python -m pytest
```

Testlerde sentetik WFDB kayıtları (`tests/wfdb_factory.py`) ve yalnızca bir eğitim fold'u kaydı (ecg_id 1, fold 3)
kullanılır. **Fold 10 kullanılmaz.**
