/**
 * Yerel backend istemcisi. İstekler yalnızca bu sitenin /api yoluna gider (next.config.ts ile yerel
 * FastAPI'ye iletilir). Harici servis çağrısı yoktur.
 *
 * Bu aşamada yalnızca doğrulama vardır; tahmin uç noktası yoktur.
 */

export type CheckStatus = "pass" | "fail" | "warn" | "skip";

export interface ValidationCheck {
  id: string;
  label: string;
  status: CheckStatus;
  detail: string;
  source: string;
}

export interface RecordSummary {
  record_name: string | null;
  fs_hz: number | null;
  n_samples: number | null;
  duration_s: number | null;
  n_leads: number | null;
  leads: string[] | null;
  units: string[] | null;
  fmt: string[] | null;
}

export interface ValidationResponse {
  valid: boolean;
  message: string;
  record: RecordSummary;
  checks: ValidationCheck[];
  prediction_performed: false;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  validation_available: boolean;
  model_loaded: boolean;
  inference_available: boolean;
}

export interface MemberPrediction {
  seed: number;
  predicted_age_years: number;
  checkpoint_sha256_prefix: string;
}

/** Backend'in döndürdüğü tahmin. Kişiye özel belirsizlik değeri, aralık, risk veya tanı alanı yoktur. */
export interface Prediction {
  configuration: "E01 Ensemble";
  analysis_role: string;
  predicted_age_years: number;
  members: MemberPrediction[];
  within_training_age_range: boolean;
  model_version: string;
  device: "cpu";
  population_error_note: string;
  numerical_note: string;
}

export interface SignalData {
  fs_hz: number;
  units: "mV";
  leads: string[];
  samples: number[][];
  model_window_s: [number, number];
}

export interface PredictResponse {
  validation: ValidationResponse;
  prediction_performed: boolean;
  prediction: Prediction | null;
  signal: SignalData | null;
}

export const MAX_UPLOAD_BYTES = 1_000_000;

export class ApiError extends Error {
  constructor(
    public readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await fetch("/api/health", { signal, cache: "no-store" });
  if (!res.ok) throw new ApiError("unavailable", "Doğrulama servisine ulaşılamadı.");
  return (await res.json()) as HealthResponse;
}

function postFiles<T>(
  path: string,
  files: File[],
  isExpected: (body: unknown) => body is T,
  onProgress?: (fraction: number) => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const form = new FormData();
    for (const f of files) form.append("files", f, f.name);

    xhr.open("POST", path);
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
    };
    xhr.onerror = () => reject(new ApiError("network", "Analiz servisine ulaşılamadı."));
    xhr.onload = () => {
      const body = xhr.response as unknown;
      if (xhr.status === 200 && isExpected(body)) {
        resolve(body);
        return;
      }
      const err = (body as { error?: { code?: string; message?: string } } | null)?.error;
      reject(new ApiError(err?.code ?? `http_${xhr.status}`, err?.message ?? "İşlem tamamlanamadı."));
    };
    xhr.send(form);
  });
}

const isValidation = (b: unknown): b is ValidationResponse => !!b && typeof b === "object" && "valid" in b;
const isPredict = (b: unknown): b is PredictResponse => !!b && typeof b === "object" && "validation" in b;

/** Yalnız doğrulama (/api/validate). */
export function validateRecord(files: File[], onProgress?: (fraction: number) => void): Promise<ValidationResponse> {
  return postFiles("/api/validate", files, isValidation, onProgress);
}

/** Doğrulama + E01 Ensemble tahmini (/api/predict). Doğrulama başarısızsa `prediction` null döner. */
export function predictRecord(files: File[], onProgress?: (fraction: number) => void): Promise<PredictResponse> {
  return postFiles("/api/predict", files, isPredict, onProgress);
}

/** Tarayıcı tarafı ön denetim: yalnız biçimsel kontrol. Asıl doğrulama backend'dedir. */
export function precheckFiles(files: File[]): string | null {
  if (files.length !== 2) return "Bir .hea ve bir .dat dosyasını birlikte seçin.";
  const byExt = new Map<string, File>();
  for (const f of files) {
    const m = /^(.+)\.(hea|dat)$/i.exec(f.name);
    if (!m) return `Desteklenmeyen dosya: ${f.name}. Yalnızca WFDB .hea ve .dat dosyaları kabul edilir.`;
    byExt.set(m[2].toLowerCase(), f);
  }
  const hea = byExt.get("hea");
  const dat = byExt.get("dat");
  if (!hea) return "WFDB başlık dosyası (.hea) eksik.";
  if (!dat) return "WFDB veri dosyası (.dat) eksik.";
  if (hea.name.slice(0, -4) !== dat.name.slice(0, -4)) return ".hea ve .dat dosyaları aynı kayda ait olmalıdır (aynı dosya adı).";
  if (hea.size + dat.size > MAX_UPLOAD_BYTES) return "Toplam dosya boyutu 1 MB sınırını aşıyor.";
  return null;
}
