import { Check, CircleMinus, TriangleAlert, X } from "lucide-react";
import type { CheckStatus, ValidationCheck } from "@/lib/api";
import { cn } from "@/lib/cn";

const CHECK_ICON: Record<CheckStatus, { Icon: typeof Check; cls: string; label: string }> = {
  pass: { Icon: Check, cls: "text-accent-700", label: "Geçti" },
  fail: { Icon: X, cls: "text-danger", label: "Başarısız" },
  warn: { Icon: TriangleAlert, cls: "text-pending", label: "Uyarı" },
  skip: { Icon: CircleMinus, cls: "text-ink-500", label: "Yapılmadı" },
};

/** Backend doğrulama kontrollerinin listesi. Durum ikon + gizli metinle verilir (yalnız renge dayanmaz). */
export function ValidationChecks({ checks }: { checks: ValidationCheck[] }) {
  return (
    <ul className="mt-2 divide-y divide-line border-y border-line">
      {checks.map((c) => {
        const { Icon, cls, label } = CHECK_ICON[c.status];
        return (
          <li key={c.id} className="flex gap-3 py-2.5">
            <Icon className={cn("mt-0.5 h-4 w-4 shrink-0", cls)} aria-hidden />
            <div className="min-w-0">
              <p className="text-[13px] font-medium text-ink-900">
                {c.label} <span className="sr-only">— {label}</span>
              </p>
              <p className="text-[13px] leading-relaxed text-ink-700">{c.detail}</p>
            </div>
          </li>
        );
      })}
    </ul>
  );
}
