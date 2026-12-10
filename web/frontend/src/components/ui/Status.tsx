import { cn } from "@/lib/cn";

/**
 * Gerçek sistem durumunu bildiren gösterge. Bir durum ancak gerçekten o durumdaysa gösterilir:
 * örneğin "ready" yalnızca servis sağlık kontrolü başarılıysa kullanılmalıdır.
 */
export type StatusTone = "ready" | "pending" | "inactive" | "error";

const dot: Record<StatusTone, string> = {
  ready: "bg-accent-500",
  pending: "bg-pending",
  inactive: "bg-ink-300",
  error: "bg-danger",
};

export function StatusIndicator({
  tone,
  label,
  detail,
  className,
  onDark = false,
}: {
  tone: StatusTone;
  label: string;
  detail?: string;
  className?: string;
  /** Koyu zeminde açık metin renkleri kullanılır. */
  onDark?: boolean;
}) {
  return (
    <p className={cn("flex items-start gap-2.5 text-sm", className)} role="status">
      <span
        className={cn("mt-[7px] h-2 w-2 shrink-0 rounded-full", tone === "pending" && onDark ? "bg-pending-on-dark" : dot[tone])}
        aria-hidden
      />
      <span>
        <span className={cn("font-medium", onDark ? "text-white" : "text-ink-900")}>{label}</span>
        {detail && <span className={onDark ? "text-ink-300" : "text-ink-500"}> — {detail}</span>}
      </span>
    </p>
  );
}

/** Küçük, düz etiket. Durum rengi taşımaz; yalnızca sınıflandırma içindir. */
export function Tag({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-sm border border-line bg-surface px-2 py-0.5 text-xs font-medium text-ink-700",
        className,
      )}
    >
      {children}
    </span>
  );
}
