import { Check, CircleDashed, Loader2, X } from "lucide-react";
import { cn } from "@/lib/cn";
import { PIPELINE_STEPS, type PipelineStepKey } from "@/lib/content";

/**
 * Analiz hattının adımları. Her adımın durumu dışarıdan, gerçek işlem durumuna göre verilir.
 * Varsayılan durum "idle"dır; bileşen kendi başına ilerleme animasyonu üretmez.
 */
export type StepState = "idle" | "active" | "done" | "failed" | "unavailable";

const STATE_LABEL: Record<StepState, string> = {
  idle: "Bekliyor",
  active: "Sürüyor",
  done: "Tamamlandı",
  failed: "Başarısız",
  unavailable: "Henüz etkin değil",
};

function StepIcon({ state, index }: { state: StepState; index: number }) {
  const common = "flex h-7 w-7 shrink-0 items-center justify-center rounded-full border text-xs font-semibold num";
  if (state === "done")
    return (
      <span className={cn(common, "border-accent-700 bg-accent-700 text-white")}>
        <Check className="h-3.5 w-3.5" aria-hidden />
      </span>
    );
  if (state === "failed")
    return (
      <span className={cn(common, "border-danger bg-danger-bg text-danger")}>
        <X className="h-3.5 w-3.5" aria-hidden />
      </span>
    );
  if (state === "active")
    return (
      <span className={cn(common, "border-accent-700 bg-accent-50 text-accent-700")}>
        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden />
      </span>
    );
  if (state === "unavailable")
    return (
      <span className={cn(common, "border-dashed border-line-strong bg-surface text-ink-500")}>
        <CircleDashed className="h-3.5 w-3.5" aria-hidden />
      </span>
    );
  return <span className={cn(common, "border-line-strong bg-surface text-ink-500")}>{index + 1}</span>;
}

export function PipelineSteps({
  states,
  orientation = "responsive",
  showDetail = true,
  className,
}: {
  states?: Partial<Record<PipelineStepKey, StepState>>;
  orientation?: "responsive" | "vertical";
  showDetail?: boolean;
  className?: string;
}) {
  const horizontal = orientation === "responsive";
  return (
    <ol
      className={cn(
        "grid gap-0",
        horizontal ? "grid-cols-1 lg:grid-cols-5" : "grid-cols-1",
        className,
      )}
    >
      {PIPELINE_STEPS.map((step, i) => {
        const state = states?.[step.key] ?? "idle";
        const last = i === PIPELINE_STEPS.length - 1;
        return (
          <li key={step.key} className={cn("relative flex gap-4 pb-6", horizontal && "lg:flex-col lg:gap-3 lg:pb-0 lg:pr-6")}>
            {!last && (
              <span
                aria-hidden
                className={cn(
                  "absolute left-[13px] top-8 bottom-1 w-px bg-line-strong",
                  horizontal && "lg:left-9 lg:right-2 lg:top-[13px] lg:bottom-auto lg:h-px lg:w-auto",
                )}
              />
            )}
            <StepIcon state={state} index={i} />
            <div className="min-w-0">
              <p className="flex flex-wrap items-baseline gap-x-2 text-sm font-semibold text-ink-900">
                {step.title}
                {state !== "idle" && <span className="text-xs font-medium text-ink-500">{STATE_LABEL[state]}</span>}
              </p>
              {showDetail && <p className="mt-1 text-[13px] leading-relaxed text-ink-700">{step.detail}</p>}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
