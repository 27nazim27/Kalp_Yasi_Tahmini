/**
 * Uygulama metinleri ve araştırma bilgileri için tek doğruluk kaynağı.
 *
 * Buradaki sayısal değerler akademik rapordan (reports/academic_report/akademik_rapor_son_surum.md,
 * Tablo 5–7) aynen aktarılmıştır. Yeni hesap içermez. Değerler değiştirilmemelidir.
 */

export const PRODUCT = {
  name: "EKG Yaş Analizi",
  subtitle: "Yapay Zekâ Destekli EKG Tabanlı Kronolojik Yaş Tahmini",
  headline: "EKG sinyallerini yapay zekâ ile analiz ederek kronolojik yaş tahmini.",
  status: "Araştırma prototipi",
} as const;

/** Sonuç ekranında ve ana sayfada aynen gösterilmesi zorunlu uyarı metni. */
export const MEDICAL_DISCLAIMER =
  "Bu uygulama araştırma amaçlı geliştirilmiştir. Üretilen değer, EKG sinyalinden yapay zekâ modeliyle tahmin edilen kronolojik yaştır. Tıbbi tanı, tedavi önerisi veya kardiyovasküler risk değerlendirmesi amacıyla kullanılamaz. Sonuçlar sağlık profesyonelinin değerlendirmesinin yerine geçmez.";

/** Kaynak kodla doğrulanmış giriş gereksinimleri (src/preprocess.py, src/data.py). */
export const LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"] as const;

export const INPUT_CONTRACT = [
  { label: "Dosya biçimi", value: "WFDB · .hea + .dat çifti" },
  { label: "Örnekleme frekansı", value: "100 Hz" },
  { label: "Süre", value: "10 s · 1000 örnek" },
  { label: "Derivasyon", value: "12 · I, II, III, aVR, aVL, aVF, V1–V6" },
  { label: "Birim", value: "mV" },
] as const;

export const UNSUPPORTED_FORMATS = "CSV, EDF, JSON, PDF ve görüntü dosyaları (JPG, PNG) bu sürümde desteklenmez.";

/** Analiz hattının adımları. Durumlar gerçek işlem durumunu yansıtmak için kullanılır. */
export const PIPELINE_STEPS = [
  {
    key: "upload",
    title: "Yükleme",
    detail: "WFDB başlık (.hea) ve veri (.dat) dosyası birlikte yüklenir.",
  },
  {
    key: "validate",
    title: "Doğrulama",
    detail: "100 Hz, 12 derivasyon, doğru sıra, 1000 örnek, mV birimi ve sinyal kalitesi denetlenir. Başarısız kayıt modele gönderilmez.",
  },
  {
    key: "preprocess",
    title: "Ön işleme",
    detail: "0,5–40 Hz Butterworth bant geçiren filtre (sıfır faz), 1–9 s penceresi, eğitim istatistikleriyle derivasyon bazında normalizasyon.",
  },
  {
    key: "predict",
    title: "Tahmin",
    detail: "Üç E01 modelinin (tohum 42, 123, 2026) tahminleri alınır; aritmetik ortalaması hesaplanır.",
  },
  {
    key: "report",
    title: "Sonuç",
    detail: "Tahmin edilen kronolojik yaş, kullanılan model sürümü ve sinyalin teknik özellikleriyle raporlanır.",
  },
] as const;

export type PipelineStepKey = (typeof PIPELINE_STEPS)[number]["key"];

/** Model kartı. "Birincil" ve "ensemble" sonuçları ayrı ve doğru etiketlenmiştir. */
export const MODEL_CARD = [
  { label: "Yapılandırma", value: "E01 Ensemble" },
  { label: "Mimari", value: "Tek boyutlu artık ağ (ResNet-1D), 4 artık blok, 6 780 385 parametre" },
  { label: "Çıkarım", value: "Üç E01 modelinin (tohum 42, 123, 2026) tahminlerinin aritmetik ortalaması" },
  { label: "Eğitim verisi", value: "PTB-XL v1.0.3, fold 1–8 · 16 853 kayıt, 14 573 hasta" },
  { label: "Ön işleme", value: "0,5–40 Hz Butterworth (4. derece, sıfır faz) · 1–9 s · derivasyon bazında z-skoru" },
  { label: "Kalibrasyon", value: "Yok (ham model çıktısı)" },
] as const;

export const TEST_RESULTS = {
  context: "PTB-XL fold 10 · önceden kilitlenmiş protokol · tek değerlendirme · 2 150 kayıt, 1 861 hasta",
  ensemble: {
    label: "E01 Ensemble (bu uygulamanın yapılandırması)",
    role: "İkincil analiz",
    mae: "7,05",
    ci: "6,81–7,30",
  },
  primary: {
    label: "E01, üç modelin ayrı metriklerinin ortalaması",
    role: "Birincil sonuç",
    mae: "7,31",
    ci: "7,085–7,556",
    pearson: "0,84",
  },
  note: "MAE, test kümesindeki ortalama mutlak hatadır (yıl). Tek bir tahmin için güven aralığı değildir.",
} as const;

/** Tablo 6: yaş grubuna göre ortalama yanlılık (tahmin − gerçek yaş), E01, fold 10, P0. */
export const AGE_GROUP_BIAS = [
  { group: "18–29", n: 117, bias: 6.85 },
  { group: "30–39", n: 153, bias: 5.81 },
  { group: "40–49", n: 237, bias: 5.79 },
  { group: "50–59", n: 404, bias: 3.2 },
  { group: "60–69", n: 481, bias: -0.11 },
  { group: "70–79", n: 452, bias: -4.48 },
  { group: "80–89", n: 306, bias: -8.69 },
] as const;

export const LIMITATIONS = [
  {
    title: "Klinik geçerlilik yoktur",
    body: "Tahmin edilen değer klinik olarak doğrulanmış bir kalp yaşı, biyobelirteç veya risk skoru değildir.",
  },
  {
    title: "Dış doğrulama yapılmamıştır",
    body: "Model yalnızca PTB-XL içinde değerlendirilmiştir. Farklı cihaz, hastane veya popülasyonda başarımı bilinmemektedir.",
  },
  {
    title: "Yaş aralığı 18–89",
    body: "Model 18–89 yaş arası kayıtlarla eğitilmiştir. Bu aralık dışındaki tahminler ayrıca işaretlenir.",
  },
  {
    title: "Tek veri biçimi",
    body: "Yalnız PTB-XL ile aynı yapıdaki 100 Hz, 12 derivasyonlu, 10 saniyelik WFDB kayıtları işlenir.",
  },
] as const;

export const PRIVACY_PRINCIPLES = [
  {
    title: "Kimlik bilgisi istenmez",
    body: "Ad, kimlik numarası, telefon veya hesap bilgisi istenmez; uygulamada kullanıcı hesabı yoktur.",
  },
  {
    title: "Dosyalar saklanmaz",
    body: "Yüklenen kayıt yalnızca analiz süresince geçici olarak işlenir ve analiz biter bitmez silinir.",
  },
  {
    title: "İçerik doğrulaması",
    body: "Dosya türü yalnızca uzantıya göre değil, başlık ve sinyal içeriğine göre doğrulanır; boyut sınırı uygulanır.",
  },
  {
    title: "Model değiştirilemez",
    body: "Uygulama yalnızca tahmin yapar. Eğitim veya model dosyalarını değiştiren bir işlev bulunmaz.",
  },
] as const;

export const DATA_ATTRIBUTION =
  "Model, PTB-XL v1.0.3 veri kümesiyle eğitilmiştir (Wagner ve ark., PhysioNet, CC BY 4.0).";
