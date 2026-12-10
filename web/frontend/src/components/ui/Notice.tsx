import { Info, TriangleAlert } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/cn";

/**
 * Bilgilendirme ve uyarı bloğu. `caution` tıbbi/bilimsel uyarılar içindir ve
 * her zaman bir ikon ve metin başlığıyla birlikte gösterilir (yalnız renge dayanmaz).
 */
export function Notice({
  tone = "info",
  title,
  children,
  className,
}: {
  tone?: "info" | "caution";
  title: string;
  children: ReactNode;
  className?: string;
}) {
  const caution = tone === "caution";
  const Icon = caution ? TriangleAlert : Info;
  return (
    <aside
      className={cn(
        "flex gap-3 rounded-md border p-4 text-sm leading-relaxed",
        caution ? "border-caution-line bg-caution-bg text-caution-text" : "border-line bg-surface-muted text-ink-700",
        className,
      )}
      aria-label={title}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div>
        <p className={cn("font-semibold", caution ? "text-caution-text" : "text-ink-900")}>{title}</p>
        <div className="mt-1">{children}</div>
      </div>
    </aside>
  );
}
