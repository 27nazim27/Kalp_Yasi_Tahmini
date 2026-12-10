import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { Logo } from "@/components/brand/Logo";
import { ButtonLink } from "@/components/ui/Button";
import { Container } from "@/components/ui/Layout";

const NAV = [
  { href: "/#surec", label: "Nasıl çalışır" },
  { href: "/#model", label: "Model" },
  { href: "/#sinirliliklar", label: "Sınırlılıklar" },
  { href: "/#gizlilik", label: "Veri ve gizlilik" },
] as const;

/** Her sayfanın en üstünde: uygulamanın niteliğini tek satırda bildiren şerit. */
export function ResearchStrip() {
  return (
    <div className="border-b border-white/10 bg-hero-deep text-ink-300">
      <Container className="flex h-8 items-center justify-center gap-2 whitespace-nowrap text-[12px] sm:justify-start">
        <span className="font-medium text-white">Araştırma prototipi</span>
        <span aria-hidden className="text-ink-500">·</span>
        <span className="sm:hidden">Tıbbi cihaz değildir</span>
        <span className="hidden sm:inline">Tıbbi cihaz değildir; tanı veya tedavi amacıyla kullanılamaz.</span>
      </Container>
    </div>
  );
}

/** Koyu ürün çerçevesi: tüm sayfalarda aynı başlık. */
export function SiteHeader() {
  return (
    <header className="sticky top-0 z-30 border-b border-white/10 bg-hero-deep">
      <Container className="flex h-16 items-center justify-between gap-6">
        <Link href="/" aria-label="EKG Yaş Analizi — ana sayfa" className="rounded-sm focus-visible:outline-white">
          <Logo tone="dark" />
        </Link>
        <nav aria-label="Ana gezinme" className="hidden lg:block">
          <ul className="flex items-center gap-1">
            {NAV.map((n) => (
              <li key={n.href}>
                <Link
                  href={n.href}
                  className="rounded-md px-3 py-2 text-sm text-ink-300 transition-colors hover:bg-white/5 hover:text-white focus-visible:outline-white"
                >
                  {n.label}
                </Link>
              </li>
            ))}
          </ul>
        </nav>
        <ButtonLink href="/analiz" variant="accent" size="md" icon={<ArrowRight className="h-4 w-4" aria-hidden />}>
          <span className="sm:hidden">Analiz</span>
          <span className="hidden sm:inline">Analize başla</span>
        </ButtonLink>
      </Container>
    </header>
  );
}
