"use client";

import { FileUp } from "lucide-react";
import { useId, useRef, useState, type DragEvent } from "react";
import { cn } from "@/lib/cn";

/**
 * WFDB yükleme alanı: sürükle-bırak veya dosya seçimi. Dosyaları yalnızca üst bileşene iletir;
 * kendisi ağ isteği yapmaz. Servis hazır değilse `disabled` ile kapatılır ve nedeni gösterilir.
 */
export function Dropzone({
  onFiles,
  disabled = false,
  disabledReason,
  className,
}: {
  onFiles?: (files: File[]) => void;
  disabled?: boolean;
  disabledReason?: string;
  className?: string;
}) {
  const inputId = useId();
  const hintId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);

  function handleDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    setOver(false);
    if (disabled) return;
    onFiles?.(Array.from(e.dataTransfer.files));
  }

  return (
    <div
      aria-disabled={disabled}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={handleDrop}
      className={cn(
        "flex flex-col items-center justify-center rounded-lg border-2 border-dashed bg-surface px-6 py-12 text-center transition-colors",
        over ? "border-accent-700 bg-accent-50" : "border-line-strong",
        disabled && "cursor-not-allowed",
        className,
      )}
    >
      <span className="flex h-11 w-11 items-center justify-center rounded-full border border-line bg-surface-muted text-ink-500">
        <FileUp className="h-5 w-5" aria-hidden />
      </span>
      <p className="mt-4 text-[15px] font-semibold text-ink-900">WFDB kaydını buraya sürükleyin</p>
      <p id={hintId} className="mt-1 text-sm text-ink-500">
        .hea ve .dat dosyası birlikte · toplam en fazla 1 MB
      </p>

      {disabled ? (
        disabledReason && (
          <p className="mt-5 max-w-sm rounded-md border border-line bg-surface-muted px-3 py-2 text-[13px] text-ink-700">
            {disabledReason}
          </p>
        )
      ) : (
        <>
          <label
            htmlFor={inputId}
            className="mt-5 inline-flex h-10 cursor-pointer items-center rounded-md border border-line-strong bg-surface px-4 text-sm font-medium text-ink-900 hover:border-ink-500 hover:bg-surface-muted has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-accent-700"
          >
            Dosya seç
            <input
              ref={inputRef}
              id={inputId}
              type="file"
              multiple
              accept=".hea,.dat"
              aria-describedby={hintId}
              className="sr-only"
              onChange={(e) => {
                onFiles?.(Array.from(e.target.files ?? []));
                if (inputRef.current) inputRef.current.value = "";
              }}
            />
          </label>
        </>
      )}
    </div>
  );
}
