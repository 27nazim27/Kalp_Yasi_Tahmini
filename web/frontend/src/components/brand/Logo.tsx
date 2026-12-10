import { cn } from "@/lib/cn";
import { PRODUCT } from "@/lib/content";

/**
 * Marka işareti: koyu lacivert kare içinde tek bir stilize dalga çizgisi ve ölçüm noktası.
 * İşaret bir simgedir; herhangi bir gerçek EKG kaydını temsil etmez.
 */
export function LogoMark({ className, title }: { className?: string; title?: string }) {
  return (
    <svg
      viewBox="0 0 32 32"
      className={cn("h-8 w-8 shrink-0", className)}
      role={title ? "img" : undefined}
      aria-hidden={title ? undefined : true}
      aria-label={title}
    >
      <rect width="32" height="32" rx="7" fill="var(--color-ink-900)" />
      <path
        d="M5 18h6.2l1.8-3.6 2.4 9.1L18.6 7l2.1 11h6.3"
        fill="none"
        stroke="var(--color-accent-300)"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="27" cy="18" r="1.7" fill="#ffffff" />
    </svg>
  );
}

export function Logo({
  className,
  compact = false,
  tone = "light",
}: {
  className?: string;
  compact?: boolean;
  /** light: açık zemin · dark: koyu zemin */
  tone?: "light" | "dark";
}) {
  const dark = tone === "dark";
  return (
    <span className={cn("inline-flex items-center gap-2.5", className)}>
      <LogoMark className={dark ? "ring-1 ring-white/15 rounded-[7px]" : undefined} />
      <span className="flex flex-col leading-none">
        <span className={cn("text-[15px] font-semibold tracking-[-0.01em]", dark ? "text-white" : "text-ink-900")}>
          {PRODUCT.name}
        </span>
        {!compact && (
          <span
            className={cn(
              "mt-1 hidden text-[11px] font-medium uppercase tracking-[0.08em] sm:block",
              dark ? "text-ink-300" : "text-ink-500",
            )}
          >
            {PRODUCT.status}
          </span>
        )}
      </span>
    </span>
  );
}
