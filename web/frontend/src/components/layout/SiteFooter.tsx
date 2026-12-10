import { LogoMark } from "@/components/brand/Logo";
import { Container } from "@/components/ui/Layout";
import { DATA_ATTRIBUTION, PRODUCT } from "@/lib/content";

export function SiteFooter() {
  return (
    <footer className="mt-auto border-t border-line bg-surface">
      <Container className="grid gap-6 py-10 text-[13px] leading-relaxed text-ink-500 md:grid-cols-[1.2fr_2fr]">
        <div className="flex items-start gap-3">
          <LogoMark className="h-7 w-7" />
          <div>
            <p className="font-semibold text-ink-900">{PRODUCT.name}</p>
            <p>{PRODUCT.subtitle}</p>
          </div>
        </div>
        <div className="space-y-2 md:text-right">
          <p>
            Akademik araştırma kapsamında geliştirilmiş bir prototiptir. Tıbbi cihaz değildir ve klinik karar desteği
            sağlamaz.
          </p>
          <p>{DATA_ATTRIBUTION}</p>
        </div>
      </Container>
    </footer>
  );
}
