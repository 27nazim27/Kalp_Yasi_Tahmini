import type { ReactNode } from "react";
import { cn } from "@/lib/cn";

export function Container({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cn("mx-auto w-full max-w-[1160px] px-5 sm:px-8", className)}>{children}</div>;
}

/** Bölüm başlığı: küçük üst etiket, başlık ve isteğe bağlı açıklama. */
export function SectionHeading({
  eyebrow,
  title,
  description,
  id,
  className,
}: {
  eyebrow: string;
  title: string;
  description?: ReactNode;
  id?: string;
  className?: string;
}) {
  return (
    <div className={cn("max-w-2xl", className)}>
      <p className="text-xs font-semibold uppercase tracking-[0.1em] text-accent-700">{eyebrow}</p>
      <h2 id={id} className="mt-3 text-2xl font-semibold tracking-[-0.015em] text-ink-900 sm:text-[28px] sm:leading-tight">
        {title}
      </h2>
      {description && <div className="mt-3 text-[15px] leading-relaxed text-ink-700">{description}</div>}
    </div>
  );
}

/** Teknik özellik listesi (anahtar–değer). Tablo yerine anlamsal tanım listesi kullanır. */
export function SpecList({
  items,
  className,
  dense = false,
}: {
  items: ReadonlyArray<{ label: string; value: ReactNode }>;
  className?: string;
  dense?: boolean;
}) {
  return (
    <dl className={cn("divide-y divide-line", className)}>
      {items.map((it) => (
        <div
          key={it.label}
          className={cn("grid grid-cols-[minmax(0,9.5rem)_1fr] gap-4", dense ? "py-2" : "py-3")}
        >
          <dt className="text-[13px] text-ink-500">{it.label}</dt>
          <dd className="text-[13px] font-medium text-ink-900 num">{it.value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** İnce kenarlıklı yüzey. Yalnızca içeriği gerçekten gruplamak gerektiğinde kullanılır. */
export function Panel({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn("rounded-lg border border-line bg-surface shadow-[var(--shadow-panel)]", className)}>{children}</div>
  );
}
