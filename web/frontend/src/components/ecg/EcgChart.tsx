"use client";

import { useId, useMemo, useState, type MouseEvent } from "react";
import { cn } from "@/lib/cn";
import type { SignalData } from "@/lib/api";

/**
 * Yüklenen kaydın GERÇEK sinyalinden 12 derivasyon grafiği. Sinyal backend'den gelir (araştırmanın okuma yolu, mV);
 * bileşen hiçbir değeri üretmez veya düzeltmez. Ölçek: 1 örnek = 1 birim (10 ms), 1 mV = 40 birim
 * (küçük kare 0,04 s × 0,1 mV; büyük kare 0,2 s × 0,5 mV).
 */
const UNITS_PER_MV = 40;
const HALF_RANGE_MV = 1.5; // her satır ±1,5 mV (kazanç ×1)
const WINDOWS_S = [10, 5, 2.5] as const;
const GAINS = [0.5, 1, 2] as const;

function fmt(n: number, d = 2) {
  return n.toFixed(d).replace(".", ",").replace("-", "−");
}

export function EcgChart({ signal }: { signal: SignalData }) {
  const fs = signal.fs_hz;
  const total = signal.samples[0]?.length ?? 0;
  const durationS = total / fs;
  // Küçük ekranda varsayılan pencere 5 s (okunabilirlik için); kullanıcı değiştirebilir.
  const [windowS, setWindowS] = useState<number>(() =>
    typeof window !== "undefined" && window.matchMedia?.("(max-width: 639px)").matches ? 5 : 10,
  );
  const [startS, setStartS] = useState(0);
  const [gain, setGain] = useState<number>(1);
  const [visible, setVisible] = useState<boolean[]>(() => signal.leads.map(() => true));
  const [hover, setHover] = useState<{ lead: number; i: number } | null>(null);
  const patternId = useId().replace(/:/g, "");

  const maxStart = Math.max(0, durationS - windowS);
  const start = Math.min(startS, maxStart);
  const i0 = Math.round(start * fs);
  const n = Math.round(windowS * fs);
  const halfUnits = HALF_RANGE_MV * UNITS_PER_MV;
  const height = halfUnits * 2;
  const scale = UNITS_PER_MV * gain;
  const [m0, m1] = signal.model_window_s;

  const paths = useMemo(
    () =>
      signal.samples.map((lead) => {
        let d = "";
        for (let k = 0; k <= n && i0 + k < lead.length; k++) {
          const y = halfUnits - lead[i0 + k] * scale;
          d += `${k === 0 ? "M" : "L"}${k} ${Math.max(-2, Math.min(height + 2, y)).toFixed(2)}`;
        }
        return d;
      }),
    [signal.samples, i0, n, halfUnits, scale, height],
  );

  const tickStep = windowS > 5 ? 1 : 0.5;
  const ticks: number[] = [];
  for (let t = Math.ceil(start / tickStep) * tickStep; t <= start + windowS + 1e-9; t += tickStep) ticks.push(t);

  function onMove(e: MouseEvent<SVGSVGElement>, lead: number) {
    const rect = e.currentTarget.getBoundingClientRect();
    const k = Math.round(((e.clientX - rect.left) / rect.width) * n);
    if (k >= 0 && k <= n && i0 + k < total) setHover({ lead, i: i0 + k });
  }

  const allOn = visible.every(Boolean);

  return (
    <figure className="space-y-4">
      {/* Kontroller */}
      <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
        <fieldset>
          <legend className="text-xs font-medium text-ink-500">Zaman penceresi</legend>
          <div className="mt-1 inline-flex rounded-md border border-line-strong bg-surface p-0.5">
            {WINDOWS_S.map((w) => (
              <button
                key={w}
                type="button"
                aria-pressed={windowS === w}
                onClick={() => setWindowS(w)}
                className={cn(
                  "rounded px-2.5 py-1 text-xs font-medium num",
                  windowS === w ? "bg-ink-900 text-white" : "text-ink-700 hover:bg-surface-muted",
                )}
              >
                {fmt(w, w % 1 ? 1 : 0)} s
              </button>
            ))}
          </div>
        </fieldset>
        <fieldset>
          <legend className="text-xs font-medium text-ink-500">Genlik kazancı</legend>
          <div className="mt-1 inline-flex rounded-md border border-line-strong bg-surface p-0.5">
            {GAINS.map((g) => (
              <button
                key={g}
                type="button"
                aria-pressed={gain === g}
                onClick={() => setGain(g)}
                className={cn(
                  "rounded px-2.5 py-1 text-xs font-medium num",
                  gain === g ? "bg-ink-900 text-white" : "text-ink-700 hover:bg-surface-muted",
                )}
              >
                ×{fmt(g, g % 1 ? 1 : 0)}
              </button>
            ))}
          </div>
        </fieldset>
        {maxStart > 0 && (
          <label className="flex min-w-[180px] flex-1 flex-col text-xs font-medium text-ink-500">
            Konum: {fmt(start, 1)}–{fmt(start + windowS, 1)} s
            <input
              type="range"
              min={0}
              max={maxStart}
              step={0.1}
              value={start}
              onChange={(e) => setStartS(Number(e.target.value))}
              className="mt-2 accent-[var(--color-accent-700)]"
            />
          </label>
        )}
      </div>

      <div className="flex flex-wrap gap-1.5" role="group" aria-label="Derivasyonları göster veya gizle">
        <button
          type="button"
          onClick={() => setVisible(signal.leads.map(() => !allOn))}
          className="rounded-sm border border-line-strong px-2 py-0.5 text-xs font-medium text-ink-700 hover:bg-surface-muted"
        >
          {allOn ? "Tümünü gizle" : "Tümünü göster"}
        </button>
        {signal.leads.map((name, j) => (
          <button
            key={name}
            type="button"
            aria-pressed={visible[j]}
            onClick={() => setVisible((v) => v.map((x, k) => (k === j ? !x : x)))}
            className={cn(
              "min-w-9 rounded-sm border px-2 py-0.5 text-xs font-semibold",
              visible[j] ? "border-ink-900 bg-ink-900 text-white" : "border-line-strong bg-surface text-ink-500",
            )}
          >
            {name}
          </button>
        ))}
      </div>

      {/* Derivasyonlar */}
      <div className="overflow-hidden rounded-md border border-line bg-surface">
        <svg width="0" height="0" className="absolute" aria-hidden>
          <defs>
            <pattern id={`${patternId}-minor`} width="4" height="4" patternUnits="userSpaceOnUse">
              <path d="M4 0H0V4" fill="none" stroke="var(--color-grid-minor)" strokeWidth="0.5" vectorEffect="non-scaling-stroke" />
            </pattern>
            <pattern id={`${patternId}-major`} width="20" height="20" patternUnits="userSpaceOnUse">
              <rect width="20" height="20" fill={`url(#${patternId}-minor)`} />
              <path d="M20 0H0V20" fill="none" stroke="var(--color-grid-major)" strokeWidth="0.8" vectorEffect="non-scaling-stroke" />
            </pattern>
          </defs>
        </svg>
        {signal.leads.map((name, j) =>
          visible[j] ? (
            <div key={name} className="grid grid-cols-[3.25rem_1fr] border-b border-line last:border-b-0">
              <div className="flex flex-col justify-between border-r border-line py-1 pl-2 pr-1 text-[10px] leading-none text-ink-500 num">
                <span className="text-xs font-semibold text-ink-900">{name}</span>
                <span>+{fmt(HALF_RANGE_MV / gain, 1)}</span>
                <span>0 mV</span>
                <span>−{fmt(HALF_RANGE_MV / gain, 1)}</span>
              </div>
              <div className="relative">
                <svg
                  viewBox={`0 0 ${n} ${height}`}
                  preserveAspectRatio="none"
                  className="block h-[84px] w-full sm:h-[96px]"
                  role="img"
                  aria-label={`${name} derivasyonu, ${fmt(start, 1)}–${fmt(start + windowS, 1)} saniye`}
                  onMouseMove={(e) => onMove(e, j)}
                  onMouseLeave={() => setHover(null)}
                >
                  <rect width={n} height={height} fill={`url(#${patternId}-major)`} />
                  {/* Modelin kullanmadığı bölümler (0–1 s ve 9–10 s) soluk gösterilir */}
                  {[
                    [0, m0],
                    [m1, durationS],
                  ].map(([a, b]) => {
                    const x0 = Math.max(0, (a - start) * fs);
                    const x1 = Math.min(n, (b - start) * fs);
                    return x1 > x0 ? <rect key={a} x={x0} y={0} width={x1 - x0} height={height} fill="var(--color-surface-muted)" opacity={0.65} /> : null;
                  })}
                  <line x1={0} x2={n} y1={halfUnits} y2={halfUnits} stroke="var(--color-line-strong)" strokeWidth={0.6} vectorEffect="non-scaling-stroke" />
                  <path d={paths[j]} fill="none" stroke="var(--color-ink-900)" strokeWidth={1.25} vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
                  {hover?.lead === j && (
                    <line x1={hover.i - i0} x2={hover.i - i0} y1={0} y2={height} stroke="var(--color-accent-700)" strokeWidth={1} vectorEffect="non-scaling-stroke" />
                  )}
                </svg>
                {hover?.lead === j && (
                  <span className="pointer-events-none absolute right-1.5 top-1 rounded-sm bg-surface/95 px-1.5 py-0.5 text-[11px] text-ink-900 num shadow-sm">
                    {fmt(hover.i / fs, 2)} s · {fmt(signal.samples[j][hover.i], 3)} mV
                  </span>
                )}
              </div>
            </div>
          ) : null,
        )}
        {/* Zaman ekseni */}
        <div className="grid grid-cols-[3.25rem_1fr] border-t border-line bg-surface-muted">
          <span className="py-1 pl-2 text-[10px] text-ink-500">s</span>
          <div className="relative h-5">
            {ticks.map((t) => (
              <span
                key={t}
                className="absolute top-1 -translate-x-1/2 text-[10px] text-ink-500 num first:translate-x-0 last:-translate-x-full"
                style={{ left: `${((t - start) / windowS) * 100}%` }}
              >
                {fmt(t, tickStep < 1 ? 1 : 0)}
              </span>
            ))}
          </div>
        </div>
      </div>

      <figcaption className="text-xs leading-relaxed text-ink-500">
        Yüklenen kaydın ham sinyali (mV, {fmt(fs, 0)} Hz). Küçük kare 0,04 s × 0,1 mV (kazanç ×1). Soluk bölümler modelin
        kullanmadığı 0–1 s ve 9–10 s aralıklarıdır; model, sinyali 0,5–40 Hz filtreledikten sonra yalnızca{" "}
        {fmt(m0, 0)}–{fmt(m1, 0)} s penceresini kullanır.
      </figcaption>
    </figure>
  );
}
