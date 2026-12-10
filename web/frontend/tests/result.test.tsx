import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { PredictionResult } from "@/components/analysis/PredictionResult";
import { EcgChart } from "@/components/ecg/EcgChart";
import type { PredictResponse, SignalData } from "@/lib/api";
import { MEDICAL_DISCLAIMER } from "@/lib/content";

afterEach(cleanup);

const LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"];

/** Test için sinyal: derivasyon j'de örnek k = (j+1)/10 · sin(k/10). Gerçek EKG iddiası yoktur. */
function fixtureSignal(): SignalData {
  return {
    fs_hz: 100,
    units: "mV",
    leads: LEADS,
    samples: LEADS.map((_, j) => Array.from({ length: 1000 }, (_, k) => Number((((j + 1) / 10) * Math.sin(k / 10)).toFixed(3)))),
    model_window_s: [1, 9],
  };
}

function fixtureResult(age = 46.84, withinRange = true): PredictResponse {
  return {
    validation: {
      valid: true,
      message: "Kayıt, araştırmanın veri gereksinimlerini karşılıyor.",
      record: { record_name: "00001_lr", fs_hz: 100, n_samples: 1000, duration_s: 10, n_leads: 12, leads: LEADS, units: ["mV"], fmt: ["16"] },
      checks: [
        { id: "sampling_rate", label: "Örnekleme frekansı", status: "pass", detail: "100 Hz", source: "x" },
        { id: "saturation", label: "Kırpılma (doygunluk)", status: "warn", detail: "Olası kırpılma: V2", source: "x" },
      ],
      prediction_performed: false,
    },
    prediction_performed: true,
    prediction: {
      configuration: "E01 Ensemble",
      analysis_role: "İkincil analiz: üç E01 modelinin tahminlerinin aritmetik ortalaması.",
      predicted_age_years: age,
      members: [
        { seed: 42, predicted_age_years: 45.9, checkpoint_sha256_prefix: "8fffe577f2c8" },
        { seed: 123, predicted_age_years: 47.1, checkpoint_sha256_prefix: "836848af172e" },
        { seed: 2026, predicted_age_years: 47.52, checkpoint_sha256_prefix: "70c3fbaca46a" },
      ],
      within_training_age_range: withinRange,
      model_version: "E01 (ResNet-1D) · 3 checkpoint",
      device: "cpu",
      population_error_note: "Ortalama mutlak hata 7,05 yıldır. Bu, popülasyon düzeyinde bir ortalamadır.",
      numerical_note: "CPU tam float32.",
    },
    signal: fixtureSignal(),
  };
}

describe("PredictionResult", () => {
  it("tahmini, E01 Ensemble — ikincil analiz etiketini ve tıbbi uyarıyı gösterir", () => {
    render(<PredictionResult result={fixtureResult()} />);
    expect(screen.getByText("47")).toBeTruthy(); // 46,84 -> 47
    expect(screen.getByText("E01 Ensemble — ikincil analiz")).toBeTruthy();
    expect(screen.getByText(/46,8 yıl/)).toBeTruthy();
    expect(screen.getByText(/popülasyon düzeyinde/)).toBeTruthy();
    expect(screen.getByText(MEDICAL_DISCLAIMER)).toBeTruthy();
  });

  it("üç modelin tahminlerini teknik ayrıntılarda ayrı gösterir", () => {
    render(<PredictionResult result={fixtureResult()} />);
    const table = screen.getByRole("table");
    expect(within(table).getByText("E01 · tohum 42")).toBeTruthy();
    expect(within(table).getByText("45,90")).toBeTruthy();
    expect(within(table).getByText("47,10")).toBeTruthy();
    expect(within(table).getByText("47,52")).toBeTruthy();
    expect(within(table).getByText("Ensemble (ortalama)")).toBeTruthy();
  });

  it("sinyal doğrulama uyarılarını gösterir", () => {
    render(<PredictionResult result={fixtureResult()} />);
    expect(screen.getByText("Sinyal doğrulama uyarıları")).toBeTruthy();
    expect(screen.getAllByText(/Olası kırpılma: V2/).length).toBeGreaterThan(0);
  });

  it("eğitim yaş aralığı dışındaki tahmini işaretler", () => {
    render(<PredictionResult result={fixtureResult(12.3, false)} />);
    expect(screen.getByText("Eğitim aralığı dışında")).toBeTruthy();
  });

  it("güven skoru, risk veya tanı ifadesi içermez", () => {
    const { container } = render(<PredictionResult result={fixtureResult()} />);
    const text = container.textContent ?? "";
    for (const bad of [/güven skoru/i, /risk skoru/i, /kalp yaşınız/i, /kalbiniz/i, /sağlıklı kalp/i, /tanı:/i, /%\s*\d+\s*güven/i]) {
      expect(bad.test(text)).toBe(false);
    }
  });

  it("tahmin yoksa (doğrulama başarısız) hiçbir sonuç göstermez", () => {
    const r = fixtureResult();
    const { container } = render(<PredictionResult result={{ ...r, prediction: null, prediction_performed: false, signal: null }} />);
    expect(container.textContent).toBe("");
  });
});

describe("EcgChart", () => {
  it("12 derivasyonun her birini gerçek örneklerden çizer", () => {
    const sig = fixtureSignal();
    const { container } = render(<EcgChart signal={sig} />);
    const traces = container.querySelectorAll('svg[role="img"] path[stroke="var(--color-ink-900)"]');
    expect(traces).toHaveLength(12);
    // V6 (j=11) çizgisinin 10. noktası: y = 60 − 1,2·sin(1)·40
    const d = traces[11].getAttribute("d") ?? "";
    const pt = d.split(/[ML]/).filter(Boolean)[10].trim().split(" ");
    expect(Number(pt[0])).toBe(10);
    expect(Number(pt[1])).toBeCloseTo(60 - Number((1.2 * Math.sin(1)).toFixed(3)) * 40, 1);
    for (const lead of LEADS) expect(screen.getByRole("img", { name: new RegExp(`^${lead} derivasyonu`) })).toBeTruthy();
  });

  it("derivasyonlar tek tek gizlenip gösterilebilir", () => {
    const { container } = render(<EcgChart signal={fixtureSignal()} />);
    fireEvent.click(screen.getByRole("button", { name: "V1" }));
    expect(container.querySelectorAll('svg[role="img"]')).toHaveLength(11);
    fireEvent.click(screen.getByRole("button", { name: "Tümünü göster" }));
    expect(container.querySelectorAll('svg[role="img"]')).toHaveLength(12);
  });

  it("zaman penceresi ile yakınlaştırır ve konum kaydırıcısı sunar", () => {
    const { container } = render(<EcgChart signal={fixtureSignal()} />);
    fireEvent.click(screen.getByRole("button", { name: "2,5 s" }));
    const svg = container.querySelector('svg[role="img"]');
    expect(svg?.getAttribute("viewBox")).toBe("0 0 250 120");
    expect(screen.getByRole("slider")).toBeTruthy();
  });
});
