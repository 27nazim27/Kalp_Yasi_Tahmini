import { FileCheck2, Lock, ServerOff, ShieldCheck, UserX } from "lucide-react";
import { PipelineSteps } from "@/components/analysis/PipelineSteps";
import { LeadGridPlaceholder } from "@/components/ecg/LeadGridPlaceholder";
import { Hero } from "@/components/home/Hero";
import { AgeBiasChart } from "@/components/research/AgeBiasChart";
import { Container, Panel, SectionHeading, SpecList } from "@/components/ui/Layout";
import { Notice } from "@/components/ui/Notice";
import {
  INPUT_CONTRACT,
  LIMITATIONS,
  MEDICAL_DISCLAIMER,
  MODEL_CARD,
  PRIVACY_PRINCIPLES,
  TEST_RESULTS,
  UNSUPPORTED_FORMATS,
} from "@/lib/content";

const PRIVACY_ICONS = [UserX, ServerOff, FileCheck2, Lock] as const;

export default function HomePage() {
  return (
    <>
      {/* ------------------------------------------------------------------ Karşılama */}
      <Hero />

      {/* ------------------------------------------------------------------ Girdi gereksinimleri */}
      <section aria-labelledby="girdi" className="border-b border-line">
        <Container className="grid gap-10 py-14 sm:py-16 lg:grid-cols-[1.15fr_1fr] lg:items-center lg:gap-16">
          <Panel className="order-last p-3 sm:p-4">
            <LeadGridPlaceholder caption="Kayıt yüklendiğinde derivasyonlar gerçek sinyalden çizilir" />
          </Panel>
          <div>
            <SectionHeading
              id="girdi"
              eyebrow="Girdi gereksinimleri"
              title="Hangi kayıt analiz edilebilir?"
              description="Model, PTB-XL ile aynı yapıdaki kayıtlarla eğitilmiştir. Bu koşulları sağlamayan bir kayıt doğrulamada reddedilir ve modele gönderilmez."
            />
            <SpecList items={INPUT_CONTRACT} dense className="mt-6" />
            <p className="mt-3 text-xs leading-relaxed text-ink-500">{UNSUPPORTED_FORMATS}</p>
          </div>
        </Container>
      </section>

      {/* ------------------------------------------------------------------ Süreç */}
      <section aria-labelledby="surec" className="border-b border-line bg-surface">
        <Container className="py-16 sm:py-20">
          <SectionHeading
            id="surec"
            eyebrow="Nasıl çalışır"
            title="Yüklemeden sonuca beş adım"
            description="Her adım bir öncekinin başarısına bağlıdır. Doğrulamadan geçmeyen bir kayıt ön işlemeye ve modele hiçbir koşulda gönderilmez."
          />
          <PipelineSteps className="mt-10" />
        </Container>
      </section>

      {/* ------------------------------------------------------------------ Model */}
      <section aria-labelledby="model" className="border-b border-line">
        <Container className="grid gap-10 py-16 sm:py-20 lg:grid-cols-[0.9fr_1.1fr] lg:gap-16">
          <div>
            <SectionHeading
              id="model"
              eyebrow="Model"
              title="Önceden kilitlenmiş bir protokolle değerlendirilmiş model"
              description={
                <>
                  <p>
                    Uygulama, araştırmanın birincil modeli E01’in üç eğitiminin (tohum 42, 123, 2026) tahminlerinin
                    ortalamasını kullanır. Model, seçim kararları test verisinden bağımsız olarak kilitlendikten sonra
                    PTB-XL’in ayrılmış test kümesinde bir kez değerlendirilmiştir.
                  </p>
                  <p className="mt-3">
                    Uygulamada yeni eğitim, kalibrasyon veya model değişikliği yapılmaz; araştırmadaki model ve ön işleme
                    aynen kullanılır.
                  </p>
                </>
              }
            />
          </div>

          <div className="space-y-5">
            <Panel className="px-5 py-2">
              <SpecList items={MODEL_CARD} />
            </Panel>

            <Panel className="overflow-hidden">
              <div className="border-b border-line bg-surface-muted px-5 py-3">
                <p className="text-sm font-semibold text-ink-900">Test sonuçları</p>
                <p className="mt-0.5 text-xs text-ink-500">{TEST_RESULTS.context}</p>
              </div>
              <div className="grid divide-y divide-line sm:grid-cols-2 sm:divide-x sm:divide-y-0">
                {[TEST_RESULTS.ensemble, TEST_RESULTS.primary].map((r) => (
                  <div key={r.label} className="px-5 py-4">
                    <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-accent-700">{r.role}</p>
                    <p className="mt-1 text-[13px] leading-snug text-ink-700">{r.label}</p>
                    <p className="mt-3 flex items-baseline gap-1.5 num">
                      <span className="text-3xl font-semibold tracking-[-0.02em] text-ink-900">{r.mae}</span>
                      <span className="text-sm text-ink-500">yıl MAE</span>
                    </p>
                    <p className="mt-1 text-xs text-ink-500 num">%95 GA {r.ci}</p>
                  </div>
                ))}
              </div>
              <p className="border-t border-line px-5 py-3 text-xs leading-relaxed text-ink-500">{TEST_RESULTS.note}</p>
            </Panel>
          </div>
        </Container>
      </section>

      {/* ------------------------------------------------------------------ Sınırlılıklar */}
      <section aria-labelledby="sinirliliklar" className="border-b border-line bg-surface">
        <Container className="py-16 sm:py-20">
          <SectionHeading
            id="sinirliliklar"
            eyebrow="Sınırlılıklar"
            title="Sonucu yorumlamadan önce bilinmesi gerekenler"
          />
          <div className="mt-10 grid gap-10 lg:grid-cols-[1.1fr_1fr] lg:gap-16">
            <div>
              <h3 className="text-base font-semibold text-ink-900">Yaşa bağlı sistematik sapma</h3>
              <p className="mt-2 text-[15px] leading-relaxed text-ink-700">
                Model genç bireylerde yaşı olduğundan fazla, ileri yaştaki bireylerde olduğundan az tahmin etme
                eğilimindedir. Bu sapma araştırmanın doğrulama ve test kümelerinde tutarlı biçimde gözlenmiştir. Bu nedenle
                tahmin ile gerçek yaş arasındaki fark, tek başına biyolojik bir anlam taşımaz.
              </p>
              <div className="mt-6">
                <AgeBiasChart />
              </div>
            </div>
            <div className="space-y-6">
              <ul className="divide-y divide-line border-y border-line">
                {LIMITATIONS.map((l) => (
                  <li key={l.title} className="py-4">
                    <p className="text-sm font-semibold text-ink-900">{l.title}</p>
                    <p className="mt-1 text-sm leading-relaxed text-ink-700">{l.body}</p>
                  </li>
                ))}
              </ul>
              <Notice tone="caution" title="Tıbbi uyarı">
                {MEDICAL_DISCLAIMER}
              </Notice>
            </div>
          </div>
        </Container>
      </section>

      {/* ------------------------------------------------------------------ Gizlilik */}
      <section aria-labelledby="gizlilik">
        <Container className="py-16 sm:py-20">
          <SectionHeading
            id="gizlilik"
            eyebrow="Veri ve gizlilik"
            title="Veri işleme ilkeleri"
            description="EKG kayıtları hassas sağlık verisi olabilir. Analiz servisi aşağıdaki ilkelere göre tasarlanmaktadır."
          />
          <ul className="mt-10 grid gap-x-10 gap-y-8 sm:grid-cols-2 lg:grid-cols-4">
            {PRIVACY_PRINCIPLES.map((p, i) => {
              const Icon = PRIVACY_ICONS[i] ?? ShieldCheck;
              return (
                <li key={p.title}>
                  <Icon className="h-5 w-5 text-accent-700" aria-hidden />
                  <p className="mt-3 text-sm font-semibold text-ink-900">{p.title}</p>
                  <p className="mt-1.5 text-sm leading-relaxed text-ink-700">{p.body}</p>
                </li>
              );
            })}
          </ul>
        </Container>
      </section>
    </>
  );
}
