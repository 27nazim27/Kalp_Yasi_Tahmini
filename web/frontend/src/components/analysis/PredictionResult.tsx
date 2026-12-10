import { TriangleAlert } from "lucide-react";
import { ValidationChecks } from "@/components/analysis/ValidationChecks";
import { EcgChart } from "@/components/ecg/EcgChart";
import { Panel, SpecList } from "@/components/ui/Layout";
import { Notice } from "@/components/ui/Notice";
import { Tag } from "@/components/ui/Status";
import type { PredictResponse } from "@/lib/api";
import { MEDICAL_DISCLAIMER } from "@/lib/content";

function fmt(n: number, d = 1) {
  return n.toFixed(d).replace(".", ",").replace("-", "−");
}

export const AGE_BIAS_NOTE =
  "Araştırmada model, genç bireylerde yaşı olduğundan fazla, ileri yaştaki bireylerde olduğundan az tahmin etme eğilimi göstermiştir (örneğin test kümesinde 18–29 yaş grubunda ortalama +6,85 yıl, 80–89 yaş grubunda −8,69 yıl). Bu nedenle tahmin ile kişinin gerçek yaşı arasındaki fark tek başına biyolojik veya klinik bir anlam taşımaz.";

/**
 * Tahmin sonucu. Yalnızca backend'in döndürdüğü değerleri gösterir; hiçbir değer üretmez, yuvarlama dışında değiştirmez.
 * Kişiye özel belirsizlik değeri, aralık, risk veya tanı gösterilmez.
 */
export function PredictionResult({ result }: { result: PredictResponse }) {
  const p = result.prediction;
  if (!p || !result.signal) return null;
  const warnings = result.validation.checks.filter((c) => c.status === "warn");
  const r = result.validation.record;

  return (
    <div className="space-y-6">
      <section aria-labelledby="sonuc-baslik" className="overflow-hidden rounded-lg border border-line bg-surface shadow-[var(--shadow-panel)]">
        <div className="bg-[linear-gradient(100deg,var(--color-hero-deep),var(--color-hero))] px-5 py-6 text-white sm:px-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 id="sonuc-baslik" className="text-sm font-semibold uppercase tracking-[0.08em] text-accent-300">
              EKG tabanlı yaş tahmini
            </h2>
            <span className="rounded-sm border border-white/20 bg-white/5 px-2 py-0.5 text-xs font-medium text-white">
              E01 Ensemble — ikincil analiz
            </span>
          </div>
          <p className="mt-4 flex items-baseline gap-2 num">
            <span className="text-6xl font-semibold tracking-[-0.03em] sm:text-7xl">{Math.round(p.predicted_age_years)}</span>
            <span className="text-xl font-medium text-ink-300">yaş</span>
          </p>
          <p className="mt-2 text-sm text-ink-300">
            Tahmin edilen kronolojik yaş <span className="num">({fmt(p.predicted_age_years, 1)} yıl)</span> · kayıt{" "}
            <span className="num">{r.record_name}</span> · analiz tamamlandı
          </p>
        </div>

        <div className="space-y-4 px-5 py-5 sm:px-7">
          {!p.within_training_age_range && (
            <Notice tone="caution" title="Eğitim aralığı dışında">
              Tahmin, modelin eğitildiği yaş aralığının (18–89) dışında kalıyor. Bu aralık dışındaki tahminlerin doğruluğu
              araştırmada değerlendirilmemiştir.
            </Notice>
          )}
          <div className="grid gap-4 text-sm leading-relaxed text-ink-700 lg:grid-cols-2">
            <div>
              <h3 className="font-semibold text-ink-900">Bu değer nasıl okunmalı?</h3>
              <p className="mt-1">{p.population_error_note}</p>
            </div>
            <div>
              <h3 className="font-semibold text-ink-900">Bilinen sınırlılık: yaşa bağlı sapma</h3>
              <p className="mt-1">{AGE_BIAS_NOTE}</p>
            </div>
          </div>
          <p className="text-[13px] text-ink-500">{p.analysis_role}</p>
        </div>
      </section>

      {warnings.length > 0 && (
        <Panel className="p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-ink-900">
            <TriangleAlert className="h-4 w-4 text-pending" aria-hidden /> Sinyal doğrulama uyarıları
          </h3>
          <ul className="mt-2 space-y-1 text-[13px] text-ink-700">
            {warnings.map((w) => (
              <li key={w.id}>
                <span className="font-medium text-ink-900">{w.label}:</span> {w.detail}
              </li>
            ))}
          </ul>
          <p className="mt-2 text-xs text-ink-500">Uyarılar kaydın reddedilmesine neden olmaz; araştırmada da bu durumlar yalnızca işaretlenmiştir.</p>
        </Panel>
      )}

      <Panel className="p-4 sm:p-5">
        <h3 className="text-sm font-semibold text-ink-900">12 derivasyonlu EKG</h3>
        <div className="mt-4">
          <EcgChart signal={result.signal} />
        </div>
      </Panel>

      <Panel className="p-5">
        <details>
          <summary className="cursor-pointer text-sm font-semibold text-ink-900">Teknik ayrıntılar</summary>
          <div className="mt-4 grid gap-6 lg:grid-cols-2">
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-[0.08em] text-ink-500">Modellerin ayrı tahminleri</h4>
              <table className="mt-2 w-full text-[13px]">
                <thead>
                  <tr className="border-b border-line text-left text-ink-500">
                    <th scope="col" className="py-1.5 font-medium">Model</th>
                    <th scope="col" className="py-1.5 text-right font-medium">Tahmin (yıl)</th>
                    <th scope="col" className="py-1.5 pl-3 text-right font-medium">Checkpoint SHA-256</th>
                  </tr>
                </thead>
                <tbody className="num">
                  {p.members.map((m) => (
                    <tr key={m.seed} className="border-b border-line">
                      <th scope="row" className="py-1.5 text-left font-medium text-ink-900">E01 · tohum {m.seed}</th>
                      <td className="py-1.5 text-right text-ink-900">{fmt(m.predicted_age_years, 2)}</td>
                      <td className="py-1.5 pl-3 text-right font-mono text-xs text-ink-500">{m.checkpoint_sha256_prefix}…</td>
                    </tr>
                  ))}
                  <tr>
                    <th scope="row" className="py-1.5 text-left font-semibold text-ink-900">Ensemble (ortalama)</th>
                    <td className="py-1.5 text-right font-semibold text-ink-900">{fmt(p.predicted_age_years, 2)}</td>
                    <td />
                  </tr>
                </tbody>
              </table>
              <p className="mt-3 text-xs leading-relaxed text-ink-500">{p.numerical_note}</p>
            </div>
            <div>
              <h4 className="text-xs font-semibold uppercase tracking-[0.08em] text-ink-500">Model ve sinyal</h4>
              <SpecList
                dense
                className="mt-1"
                items={[
                  { label: "Model sürümü", value: p.model_version },
                  { label: "Hesaplama", value: `${p.device.toUpperCase()} · tam float32 · yerel sunucu` },
                  { label: "Örnekleme", value: `${r.fs_hz} Hz · ${r.n_samples} örnek · ${r.duration_s} s` },
                  { label: "Derivasyon", value: r.leads?.join(", ") ?? "—" },
                  { label: "Ön işleme", value: "0,5–40 Hz Butterworth (sıfır faz) · 1–9 s · eğitim istatistikleriyle normalizasyon" },
                ]}
              />
            </div>
          </div>
          <div className="mt-6">
            <h4 className="text-xs font-semibold uppercase tracking-[0.08em] text-ink-500">Doğrulama kontrolleri</h4>
            <ValidationChecks checks={result.validation.checks} />
          </div>
        </details>
      </Panel>

      <Notice tone="caution" title="Tıbbi uyarı">
        {MEDICAL_DISCLAIMER}
      </Notice>
      <div className="flex flex-wrap gap-2">
        <Tag>Araştırma prototipi</Tag>
        <Tag>Klinik olarak doğrulanmış bir kalp yaşı ölçümü değildir</Tag>
      </div>
    </div>
  );
}
