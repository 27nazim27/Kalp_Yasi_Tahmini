import Image from "next/image";
import { Activity, ArrowRight, Lock } from "lucide-react";
import { ButtonLink } from "@/components/ui/Button";
import { Container } from "@/components/ui/Layout";
import { PRODUCT } from "@/lib/content";

/** Kaynak: kullanıcının sağladığı konsept görselin yazısız sağ bölümü (611 × 522, WebP). */
export const HERO_IMAGE = {
  src: "/assets/hero-ekg-kalp.webp",
  width: 611,
  height: 522,
} as const;

export const HERO_IMAGE_NOTE = "Temsili görsel; gerçek bir EKG kaydı veya analiz sonucu değildir.";

/**
 * Ana sayfa açılış alanı. Başlık, açıklama ve düğmeler gerçek HTML'dir; görsel yalnızca atmosfer içindir
 * (dekoratif, ekran okuyuculara okunmaz). Düğme analiz başlatmaz, analiz sayfasına yönlendirir.
 */
export function Hero() {
  return (
    <section
      aria-labelledby="baslik"
      className="relative overflow-hidden bg-[linear-gradient(100deg,var(--color-hero-deep)_0%,var(--color-hero-deep)_38%,var(--color-hero)_78%)] text-white"
    >
      <Container className="grid items-center gap-0 lg:grid-cols-[1fr_1.02fr] lg:gap-10">
        {/* Görsel: mobilde üstte bant, masaüstünde sağ sütun */}
        <figure className="relative -mx-5 sm:-mx-8 lg:order-last lg:mx-0">
          {/* Kenarlar maskeyle saydamlaşır: hangi zemin rengi olursa olsun dikişsiz karışır */}
          <div className="relative h-[250px] sm:h-[340px] lg:h-[580px]">
            <Image
              src={HERO_IMAGE.src}
              width={HERO_IMAGE.width}
              height={HERO_IMAGE.height}
              alt=""
              aria-hidden
              preload
              sizes="(min-width: 1024px) 600px, 100vw"
              className="h-full w-full object-cover object-[50%_45%] [mask-image:linear-gradient(to_bottom,transparent_0%,#000_18%,#000_70%,transparent_100%)] lg:[mask-image:radial-gradient(closest-side,#000_58%,transparent_100%)]"
            />
          </div>
          <figcaption className="absolute bottom-1 right-5 text-[11px] text-ink-300 sm:right-8 lg:bottom-8 lg:right-2">
            {HERO_IMAGE_NOTE}
          </figcaption>
        </figure>

        {/* Metin */}
        <div className="relative pb-14 pt-6 sm:pb-16 lg:py-24">
          <p className="inline-flex items-center gap-2 rounded-sm border border-white/15 bg-white/5 px-2.5 py-1 text-[11px] font-semibold uppercase tracking-[0.1em] text-accent-300">
            <span className="h-1.5 w-1.5 rounded-full bg-accent-300" aria-hidden />
            {PRODUCT.status}
          </p>
          <h1
            id="baslik"
            className="mt-5 text-[40px] font-semibold leading-[1.05] tracking-[-0.03em] sm:text-[52px] lg:text-[60px]"
          >
            {PRODUCT.name}
          </h1>
          <p className="mt-4 text-lg font-medium leading-snug text-accent-300 sm:text-xl">{PRODUCT.subtitle}</p>
          <span aria-hidden className="mt-6 block h-px w-16 bg-accent-300/70" />
          <p className="mt-6 max-w-xl text-[16px] leading-relaxed text-ink-300 sm:text-[17px]">
            <span className="text-white">{PRODUCT.headline}</span> On saniyelik, 12 derivasyonlu dinlenim EKG kaydı,
            PTB-XL üzerinde eğitilmiş bir derin öğrenme modeliyle işlenir; sonuç yöntem ve sınırlılıklarıyla birlikte
            raporlanır.
          </p>
          <div className="mt-8 flex flex-col gap-3 sm:flex-row">
            <ButtonLink
              href="/analiz"
              variant="accent"
              size="lg"
              className="gap-2.5"
              icon={<ArrowRight className="h-4 w-4" aria-hidden />}
            >
              <Activity className="h-4 w-4" aria-hidden />
              EKG Analizine Başla
            </ButtonLink>
            <ButtonLink href="#model" variant="outlineDark" size="lg">
              Yöntemi incele
            </ButtonLink>
          </div>
          <p className="mt-8 flex items-start gap-2.5 border-t border-white/10 pt-5 text-sm text-ink-300">
            <Lock className="mt-0.5 h-4 w-4 shrink-0 text-accent-300" aria-hidden />
            <span>
              <span className="font-medium text-white">Yerel analiz.</span> Model bu bilgisayarda çalışan sunucuda yürütülür;
              EKG verileri harici bir servise gönderilmez.
            </span>
          </p>
        </div>
      </Container>
    </section>
  );
}
