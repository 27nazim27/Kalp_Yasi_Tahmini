import type { Metadata } from "next";
import { ArrowLeft } from "lucide-react";
import { ValidationWorkbench } from "@/components/analysis/ValidationWorkbench";
import { ButtonLink } from "@/components/ui/Button";
import { Container, Panel, SpecList } from "@/components/ui/Layout";
import { Notice } from "@/components/ui/Notice";
import { INPUT_CONTRACT, MEDICAL_DISCLAIMER, UNSUPPORTED_FORMATS } from "@/lib/content";

export const metadata: Metadata = { title: "EKG analizi" };

export default function AnalysisPage() {
  return (
    <Container className="py-10 sm:py-14">
      <ButtonLink href="/" variant="ghost" className="-ml-3" icon={null}>
        <ArrowLeft className="h-4 w-4" aria-hidden /> Ana sayfa
      </ButtonLink>

      <div className="mt-4 border-b border-line pb-8">
        <h1 className="text-[28px] font-semibold tracking-[-0.02em] text-ink-900 sm:text-[32px]">EKG analizi</h1>
        <p className="mt-2 max-w-2xl text-[15px] leading-relaxed text-ink-700">
          12 derivasyonlu, 100 Hz, 10 saniyelik WFDB kaydı yükleyin. Kayıt önce araştırmanın veri gereksinimlerine göre
          doğrulanır; yalnızca doğrulamadan geçerse E01 Ensemble modeliyle analiz edilir.
        </p>
      </div>

      <div className="mt-8 grid gap-8 lg:grid-cols-[1.4fr_1fr]">
        <ValidationWorkbench />

        <aside className="space-y-6">
          <Panel className="px-5 pb-2 pt-4">
            <h2 className="text-sm font-semibold text-ink-900">Kabul edilen kayıt</h2>
            <SpecList items={INPUT_CONTRACT} dense className="mt-2" />
            <p className="border-t border-line py-3 text-xs leading-relaxed text-ink-500">{UNSUPPORTED_FORMATS}</p>
          </Panel>
          <Notice tone="info" title="Veri işleme">
            Dosyalar yalnızca bu bilgisayarda çalışan yerel servise gönderilir, analiz süresince geçici olarak işlenir
            ve hemen silinir. Model yerel sunucuda çalışır; hiçbir harici servise veri gönderilmez.
          </Notice>
          <Notice tone="caution" title="Tıbbi uyarı">
            {MEDICAL_DISCLAIMER}
          </Notice>
        </aside>
      </div>
    </Container>
  );
}
