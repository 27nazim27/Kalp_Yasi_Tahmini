# EKG Yaş Analizi — Frontend

Yapay Zekâ Destekli EKG Tabanlı Kronolojik Yaş Tahmini. **Araştırma prototipi; tıbbi cihaz değildir.**

Next.js 16 (App Router) · TypeScript · Tailwind CSS 4 · Lucide · Inter (yerel paket, internet gerektirmez).

## Komutlar

```bash
npm install
npm run dev        # geliştirme sunucusu: http://localhost:3000
npm run lint       # ESLint
npm run typecheck  # TypeScript
npm test           # Vitest (bileşen, içerik ve dil denetimi testleri)
npm run build      # üretim derlemesi
```

## Durum (Aşama 2)

- Tasarım sistemi, ana sayfa ve analiz sayfası iskeleti hazır.
- **Dosya yükleme ve model bağlantısı henüz yoktur.** Analiz sayfası bunu açıkça belirtir; hiçbir sahte sonuç veya sahte
  EKG grafiği gösterilmez.

## Yapı

| Klasör | İçerik |
|---|---|
| `src/app/` | Sayfalar (`/`, `/analiz`), kök layout, tasarım belirteçleri (`globals.css`) |
| `src/lib/content.ts` | Ürün metinleri, zorunlu tıbbi uyarı, girdi gereksinimleri ve akademik rapordan aktarılan değerler (tek kaynak) |
| `src/components/ui/` | Temel bileşenler: düğme, durum göstergesi, uyarı bloğu, düzen ve özellik listesi |
| `src/components/brand/` | Logo |
| `src/components/analysis/` | Analiz adımları (durumlar yalnızca gerçek işlem durumundan verilir) |
| `src/components/ecg/` | EKG kâğıdı ızgarası (sinyal izi içermez) |
| `src/components/upload/` | Yükleme alanı kabuğu (Aşama 2'de devre dışı) |
| `src/components/research/` | Araştırma bulguları (yaş yanlılığı, rapor Tablo 6) |
| `tests/` | Vitest testleri |

## İlkeler

- Araştırma klasörlerine (`src/`, `runs/`, `configs/`, `data/`, `tests/`, `reports/` — proje kökünde) dokunulmaz.
- "Kalp yaşı", risk veya güven skoru gibi klinik iddialar kullanılmaz; `tests/content.test.ts` bunu denetler.
- Model sonucu yalnızca gerçek backend yanıtından gösterilir.
