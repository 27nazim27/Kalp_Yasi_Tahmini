# Kalp_Yasi_Tahmini — 12 Derivasyonlu EKG'den Derin Öğrenme ile Kronolojik Yaş Tahmini

On saniyelik, 12 derivasyonlu dinlenim EKG'sinden kişinin **kronolojik yaşını** tahmin eden bir derin öğrenme (regresyon)
projesi ve modeli kullanan, tamamen yerel çalışan bir web prototipi.

> **Araştırma prototipidir; tıbbi cihaz değildir.** Tahmin edilen yaş klinik bir "kalp yaşı", tanı aracı veya doğrulanmış
> bir biyobelirteç değildir.

## Özet

| | |
|---|---|
| **Veri seti** | [PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet, CC BY 4.0), 100 Hz kayıtlar |
| **Kohort** | 21 357 kayıt / 18 488 hasta (yaş 18–89; teknik olarak kusurlu kayıtlar dışlandı) |
| **Veri ayrımı** | Hasta düzeyinde PTB-XL `strat_fold`: eğitim fold 1–8 (%78,9) · doğrulama fold 9 (%9,9) · test fold 10 (%10,1) |
| **Ön işleme** | 0,5–40 Hz 4. derece Butterworth (sıfır fazlı), 1–9 s pencere (12 × 800), derivasyon bazlı z-skoru |
| **Model** | ResNet1D (tek boyutlu artık ağ, 6 780 385 parametre), L1 kaybı, AdamW |
| **Değerlendirme** | Model, protokol ve değerlendirme kodu SHA-256 ile kilitlendi; test kümesi **bir kez** değerlendirildi |

### Test sonuçları (fold 10, 2 150 kayıt)

| Model | MAE (yıl) | RMSE (yıl) | Pearson r |
|---|---|---|---|
| **E01 (nihai model, 3 tohum ortalaması)** | **7,31** (%95 GA 7,08–7,56) | 9,27 | 0,84 |
| E01 ensemble (3 tohumun ortalaması) | 7,05 | 8,90 | 0,85 |
| E09 ensemble (yaş grubu ağırlıklı kayıp) | 7,04 | 8,99 | 0,85 |
| E10 ensemble (yaş grubu dengeli örnekleme) | 7,11 | 9,06 | 0,85 |

Model yaşa bağlı sistematik bir yanlılık gösterir: gençlerde yaşı fazla (18–29: +6,85 yıl), yaşlılarda eksik (80–89: −8,69 yıl)
tahmin eder. Sonuçlar PTB-XL içi bir değerlendirmedir; dış kohortta doğrulanmamıştır.

### Deneyler

| Deney | Değişen faktör | Tohum |
|---|---|---|
| E01 | Birincil yapılandırma (nihai model) | 42, 123, 2026 |
| E02 / E03 / E04 | Normalizasyon yok / global normalizasyon / tam 0–10 s pencere | 42 |
| E09 | Yaş grubu ağırlıklı L1 kaybı | 42, 123, 2026 |
| E10 | Yaş grubu dengeli örnekleme | 42, 123, 2026 |

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `src/` | Araştırma kodu: veri denetimi, ön işleme, kohort, model, eğitim, OOF kalibrasyon, nihai değerlendirme |
| `configs/` | Deney yapılandırmaları (E01–E10) |
| `tests/` | Araştırma testleri (pytest) |
| `notebooks/` | Veri denetimi ve hazırlık defterleri (çıktılar temizlenmiştir) |
| `web/backend/` | Yerel FastAPI servisi: WFDB doğrulaması ve E01 ensemble tahmini (CPU) |
| `web/frontend/` | Next.js arayüzü |

## Depoda bulunmayanlar

- **Veri seti:** PTB-XL bu depoya eklenmemiştir. PhysioNet'ten indirip `data/ptbxl/` klasörüne yerleştirin
  (`ptbxl_database.csv`, `scp_statements.csv`, `records100/`).
- **İşlenmiş veri, eğitilmiş model ağırlıkları (`runs/`) ve raporlar (`reports/`):** boyut ve paylaşım politikası nedeniyle
  dahil edilmemiştir. Web uygulamasının tahmin yapabilmesi için modellerin yeniden eğitilmesi ve model seçim kilidinin
  oluşturulması gerekir.

## Kurulum ve çalıştırma

```powershell
# Python 3.12 — GPU için: --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python src/preprocess.py                                   # veri denetimi + ön işleme
python src/cohort_v2.py                                    # kohort ve kapsamlar
python src/train.py --experiment E01_primary --dry-run     # kontrol (eğitim yapılmaz)
python src/train.py --experiment E01_primary --seed 42 --confirm-training
pytest tests
```

Web uygulaması (modeller eğitildikten sonra):

```powershell
cd web\backend
python -m venv --system-site-packages .venv
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

cd web\frontend
npm install
npm run build
npm run start            # http://localhost:3000
```

Windows'ta `Baslat.bat` / `Durdur.bat` bu adımları otomatikleştirir. Uygulama hiçbir harici API veya bulut servisi kullanmaz;
EKG verileri bilgisayardan dışarı gönderilmez.

## Veri seti atfı

Bu proje PTB-XL veri setini kullanır (CC BY 4.0):

- Wagner P, Strodthoff N, Bousseljot R-D, ve ark. PTB-XL, a large publicly available electrocardiography dataset.
  *Sci Data*. 2020;7:154. doi:10.1038/s41597-020-0495-6
- Wagner P, Strodthoff N, Bousseljot R, Samek W, Schaeffter T. PTB-XL, a large publicly available electrocardiography
  dataset (version 1.0.3). PhysioNet. 2022. doi:10.13026/kfzx-aw45
- Goldberger AL, ve ark. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*. 2000;101(23):e215–e220.

Model mimarisi Ribeiro ve ark. (*Nat Commun* 2020;11:1760) ile Lima ve ark. (*Nat Commun* 2021;12:5117) çalışmalarından
uyarlanmıştır.
