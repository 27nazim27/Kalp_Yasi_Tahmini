import type { Metadata, Viewport } from "next";
import "@fontsource-variable/inter";
import "./globals.css";
import { ResearchStrip, SiteHeader } from "@/components/layout/SiteHeader";
import { SiteFooter } from "@/components/layout/SiteFooter";
import { PRODUCT } from "@/lib/content";

export const metadata: Metadata = {
  title: { default: `${PRODUCT.name} — ${PRODUCT.status}`, template: `%s · ${PRODUCT.name}` },
  description: `${PRODUCT.subtitle}. Araştırma amaçlıdır; tıbbi tanı veya risk değerlendirmesi için kullanılamaz.`,
  robots: { index: false, follow: false },
};

export const viewport: Viewport = {
  themeColor: "#0b1b33",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="tr" className="h-full antialiased">
      <body className="flex min-h-full flex-col">
        <a
          href="#icerik"
          className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-3 focus:z-50 focus:rounded-md focus:bg-surface focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-ink-900 focus:shadow-[var(--shadow-panel)]"
        >
          İçeriğe geç
        </a>
        <ResearchStrip />
        <SiteHeader />
        <main id="icerik" className="flex-1">
          {children}
        </main>
        <SiteFooter />
      </body>
    </html>
  );
}
