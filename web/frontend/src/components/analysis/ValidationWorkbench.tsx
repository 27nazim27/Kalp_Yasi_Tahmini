"use client";

import { RotateCcw, X } from "lucide-react";
import { useEffect, useState } from "react";
import { PipelineSteps, type StepState } from "@/components/analysis/PipelineSteps";
import { PredictionResult } from "@/components/analysis/PredictionResult";
import { ValidationChecks } from "@/components/analysis/ValidationChecks";
import { Button } from "@/components/ui/Button";
import { Panel, SpecList } from "@/components/ui/Layout";
import { StatusIndicator } from "@/components/ui/Status";
import { Dropzone } from "@/components/upload/Dropzone";
import { ApiError, fetchHealth, precheckFiles, predictRecord, type HealthResponse, type PredictResponse } from "@/lib/api";
import { cn } from "@/lib/cn";

type Health = "checking" | "ready" | "validation_only" | "unavailable";
type Phase = "idle" | "uploading" | "processing" | "done" | "error";

/**
 * Analiz akışı: yükleme → (sunucuda) doğrulama → ön işleme → tahmin → sonuç.
 * Adım durumları yalnızca gerçek olaylardan türetilir: yükleme ilerlemesi tarayıcının ağ olaylarından, diğerleri
 * sunucunun yanıtından. Doğrulama başarısızsa tahmin adımları başlamamış olarak kalır.
 */
export function ValidationWorkbench() {
  const [health, setHealth] = useState<Health>("checking");
  const [phase, setPhase] = useState<Phase>("idle");
  const [progress, setProgress] = useState(0);
  const [fileNames, setFileNames] = useState<string[]>([]);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<{ stage: "upload" | "server"; message: string } | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    fetchHealth(ctrl.signal)
      .then((h: HealthResponse) =>
        setHealth(h.inference_available ? "ready" : h.validation_available ? "validation_only" : "unavailable"),
      )
      .catch(() => {
        if (!ctrl.signal.aborted) setHealth("unavailable");
      });
    return () => ctrl.abort();
  }, []);

  async function handleFiles(files: File[]) {
    setResult(null);
    setError(null);
    setFileNames(files.map((f) => f.name));
    const problem = precheckFiles(files);
    if (problem) {
      setPhase("error");
      setError({ stage: "upload", message: problem });
      return;
    }
    setPhase("uploading");
    setProgress(0);
    try {
      const res = await predictRecord(files, (p) => {
        setProgress(p);
        if (p >= 1) setPhase("processing");
      });
      setResult(res);
      setPhase("done");
    } catch (e) {
      const err = e instanceof ApiError ? e : new ApiError("unknown", "İşlem tamamlanamadı.");
      setPhase("error");
      setError({ stage: err.code === "network" ? "upload" : "server", message: err.message });
    }
  }

  function reset() {
    setPhase("idle");
    setResult(null);
    setError(null);
    setFileNames([]);
    setProgress(0);
  }

  const valid = result?.validation.valid ?? false;
  const predicted = result?.prediction_performed ?? false;
  const steps: Record<string, StepState> = {
    upload: phase === "uploading" ? "active" : phase === "idle" ? "idle" : error?.stage === "upload" ? "failed" : "done",
    validate:
      phase === "processing" ? "active" : phase === "done" ? (valid ? "done" : "failed") : error?.stage === "server" ? "failed" : "idle",
    preprocess: phase === "done" && predicted ? "done" : "idle",
    predict: phase === "done" && predicted ? "done" : "idle",
    report: phase === "done" && predicted ? "done" : "idle",
  };
  const busy = phase === "uploading" || phase === "processing";
  const showDropzone = phase === "idle" || phase === "error";

  return (
    <div className="space-y-6">
      <ServiceStatus health={health} />

      {showDropzone && (
        <Dropzone
          onFiles={handleFiles}
          disabled={health !== "ready"}
          disabledReason={
            health === "checking"
              ? "Analiz servisinin durumu denetleniyor…"
              : health === "validation_only"
                ? "Model yüklenemedi; tahmin şu anda yapılamıyor. Dosya kabul edilmez."
                : "Analiz servisine ulaşılamadı. Yerel backend çalışmıyor olabilir; dosya kabul edilmez."
          }
        />
      )}

      {!showDropzone && (
        <Panel className="p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-sm font-semibold text-ink-900">{fileNames.join(" · ")}</p>
            {phase === "done" && (
              <Button variant="secondary" onClick={reset} icon={<RotateCcw className="h-4 w-4" aria-hidden />}>
                Başka kayıt analiz et
              </Button>
            )}
          </div>
          {busy && (
            <div className="mt-3" aria-live="polite">
              <div
                role="progressbar"
                aria-label="Yükleme ilerlemesi"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(progress * 100)}
                className="h-1.5 overflow-hidden rounded-full bg-surface-muted"
              >
                <div className="h-full bg-accent-700 transition-[width]" style={{ width: `${Math.round(progress * 100)}%` }} />
              </div>
              <p className="mt-2 text-[13px] text-ink-500">
                {phase === "uploading"
                  ? `Yükleniyor… %${Math.round(progress * 100)}`
                  : "Sunucu kaydı doğruluyor ve geçerliyse modeli çalıştırıyor…"}
              </p>
            </div>
          )}
          {result && !result.validation.valid && <InvalidRecord result={result} />}
        </Panel>
      )}

      {error && (
        <p role="alert" className="rounded-md border border-danger/30 bg-danger-bg px-4 py-3 text-sm text-danger">
          {error.message}
        </p>
      )}

      {result?.prediction && <PredictionResult result={result} />}

      <Panel className="p-5">
        <h2 className="text-sm font-semibold text-ink-900">Analiz adımları</h2>
        <PipelineSteps orientation="vertical" className="mt-5" states={steps} />
      </Panel>
    </div>
  );
}

function ServiceStatus({ health }: { health: Health }) {
  if (health === "checking") return <StatusIndicator tone="pending" label="Servis durumu denetleniyor" />;
  if (health === "ready")
    return <StatusIndicator tone="ready" label="Analiz servisi hazır" detail="E01 Ensemble yerel sunucuda, CPU üzerinde çalışıyor." />;
  if (health === "validation_only")
    return <StatusIndicator tone="error" label="Model yüklenemedi" detail="tahmin şu anda yapılamıyor." />;
  return <StatusIndicator tone="error" label="Analiz servisine ulaşılamadı" detail="yerel backend çalışmıyor olabilir." />;
}

function InvalidRecord({ result }: { result: PredictResponse }) {
  const r = result.validation.record;
  const summary = [
    { label: "Kayıt", value: r.record_name ?? "—" },
    { label: "Örnekleme", value: r.fs_hz != null ? `${r.fs_hz} Hz` : "—" },
    { label: "Örnek / süre", value: r.n_samples != null ? `${r.n_samples} · ${r.duration_s ?? "—"} s` : "—" },
    { label: "Derivasyon", value: r.leads?.length ? r.leads.join(", ") : "—" },
    { label: "Birim", value: r.units?.length ? r.units.join(", ") : "—" },
  ];
  return (
    <div className="mt-4">
      <div className={cn("flex items-start gap-3 rounded-md border px-4 py-3", "border-danger/30 bg-danger-bg")}>
        <X className="mt-0.5 h-5 w-5 shrink-0 text-danger" aria-hidden />
        <div>
          <p className="text-sm font-semibold text-danger">Kayıt doğrulamadan geçmedi</p>
          <p className="mt-0.5 text-[13px] text-ink-700">{result.validation.message} Tahmin yapılmadı.</p>
        </div>
      </div>
      <SpecList items={summary} dense className="mt-4" />
      <h3 className="mt-5 text-sm font-semibold text-ink-900">Kontroller</h3>
      <ValidationChecks checks={result.validation.checks} />
    </div>
  );
}

