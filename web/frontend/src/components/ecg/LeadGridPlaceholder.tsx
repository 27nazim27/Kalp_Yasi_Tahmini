import { cn } from "@/lib/cn";

/**
 * 12 derivasyonun standart 3 × 4 yerleşimini EKG kâğıdı ızgarası üzerinde gösterir.
 * BİLİNÇLİ OLARAK SİNYAL İZİ İÇERMEZ: gerçek kayıt yüklenmeden hiçbir EKG dalgası çizilmez.
 * Aşama 3'te aynı ızgara, yüklenen gerçek sinyali çizen bileşenin zemini olarak kullanılacaktır.
 */
const LAYOUT = [
  ["I", "aVR", "V1", "V4"],
  ["II", "aVL", "V2", "V5"],
  ["III", "aVF", "V3", "V6"],
] as const;

// Ölçek: 1 küçük kare = 4 px (0,04 s × 0,1 mV). 1 büyük kare = 5 küçük kare.
const MINOR = 4;
const MAJOR = MINOR * 5;
const COL_W = MAJOR * 5; // 1 s (25 mm/s eşdeğeri: 5 büyük kare)
const ROW_H = MAJOR * 3;

export function LeadGridPlaceholder({ className, caption }: { className?: string; caption?: string }) {
  const width = COL_W * 4;
  const height = ROW_H * 3;
  return (
    <figure className={cn("overflow-hidden rounded-md border border-line bg-surface", className)}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="block h-auto w-full"
        role="img"
        aria-label="12 derivasyon yerleşimi: boş EKG kâğıdı ızgarası. Sinyal yüklenmedi."
      >
        <defs>
          <pattern id="ecg-minor" width={MINOR} height={MINOR} patternUnits="userSpaceOnUse">
            <path d={`M ${MINOR} 0 L 0 0 0 ${MINOR}`} fill="none" stroke="var(--color-grid-minor)" strokeWidth="0.6" />
          </pattern>
          <pattern id="ecg-major" width={MAJOR} height={MAJOR} patternUnits="userSpaceOnUse">
            <rect width={MAJOR} height={MAJOR} fill="url(#ecg-minor)" />
            <path d={`M ${MAJOR} 0 L 0 0 0 ${MAJOR}`} fill="none" stroke="var(--color-grid-major)" strokeWidth="0.9" />
          </pattern>
        </defs>
        <rect width={width} height={height} fill="url(#ecg-major)" />
        {LAYOUT.map((row, r) =>
          row.map((lead, c) => (
            <g key={lead} transform={`translate(${c * COL_W}, ${r * ROW_H})`}>
              {c > 0 && <line x1="0" y1="6" x2="0" y2={ROW_H - 6} stroke="var(--color-line-strong)" strokeWidth="1" />}
              <text x="7" y="15" fontSize="10" fontWeight="600" fill="var(--color-ink-700)" fontFamily="var(--font-sans)">
                {lead}
              </text>
            </g>
          )),
        )}
      </svg>
      {caption && (
        <figcaption className="border-t border-line bg-surface-muted px-3 py-2 text-center text-xs text-ink-500">
          {caption}
        </figcaption>
      )}
    </figure>
  );
}
