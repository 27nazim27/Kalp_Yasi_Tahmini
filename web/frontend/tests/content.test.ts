import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { AGE_GROUP_BIAS, LEADS, MEDICAL_DISCLAIMER, PRODUCT, TEST_RESULTS } from "@/lib/content";

describe("içerik ve bilimsel etiketler", () => {
  it("tıbbi uyarı metni onaylanan metinle birebir aynıdır", () => {
    expect(MEDICAL_DISCLAIMER).toBe(
      "Bu uygulama araştırma amaçlı geliştirilmiştir. Üretilen değer, EKG sinyalinden yapay zekâ modeliyle tahmin edilen kronolojik yaştır. Tıbbi tanı, tedavi önerisi veya kardiyovasküler risk değerlendirmesi amacıyla kullanılamaz. Sonuçlar sağlık profesyonelinin değerlendirmesinin yerine geçmez.",
    );
  });

  it("ürün adı ve alt başlık onaylanan metinlerdir", () => {
    expect(PRODUCT.name).toBe("EKG Yaş Analizi");
    expect(PRODUCT.subtitle).toBe("Yapay Zekâ Destekli EKG Tabanlı Kronolojik Yaş Tahmini");
  });

  it("derivasyon sırası araştırma koduyla aynıdır (src/preprocess.py LEADS)", () => {
    expect(LEADS.map((l) => l.toUpperCase())).toEqual([
      "I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6",
    ]);
  });

  it("ensemble ikincil, üç model metrik ortalaması birincil olarak etiketlenir", () => {
    expect(TEST_RESULTS.ensemble.role).toBe("İkincil analiz");
    expect(TEST_RESULTS.ensemble.label).toContain("E01 Ensemble");
    expect(TEST_RESULTS.primary.role).toBe("Birincil sonuç");
    expect(TEST_RESULTS.ensemble.mae).not.toBe(TEST_RESULTS.primary.mae);
  });

  it("yaş grubu değerleri akademik rapor Tablo 6 ile aynıdır ve toplam n = 2150 (P0)", () => {
    expect(AGE_GROUP_BIAS.map((g) => g.bias)).toEqual([6.85, 5.81, 5.79, 3.2, -0.11, -4.48, -8.69]);
    expect(AGE_GROUP_BIAS.reduce((s, g) => s + g.n, 0)).toBe(2150);
  });
});

/** Klinik iddia içeren ifadeler arayüz kaynak kodunun hiçbir yerinde geçmemelidir. */
const FORBIDDEN = [
  /kalbinizin/i,
  /kalbiniz\b/i,
  /kalp yaşınız/i,
  /hastalık riskiniz/i,
  /sağlıklı kalp/i,
  /sağlıksız kalp/i,
  /güven skoru/i,
  /klinik doğruluk/i,
];

function sourceFiles(dir: string): string[] {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    return statSync(p).isDirectory() ? sourceFiles(p) : /\.(tsx?|css)$/.test(name) ? [p] : [];
  });
}

describe("dil denetimi", () => {
  const files = sourceFiles(join(__dirname, "..", "src"));

  it("taranacak kaynak dosya bulunur", () => {
    expect(files.length).toBeGreaterThan(5);
  });

  it.each(FORBIDDEN.map((re) => [re.source, re] as const))("yasaklı ifade yok: %s", (_name, re) => {
    const hits = files.filter((f) => re.test(readFileSync(f, "utf8")));
    expect(hits).toEqual([]);
  });
});
