import { existsSync } from "node:fs";
import { join } from "node:path";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import AnalysisPage from "@/app/analiz/page";
import HomePage from "@/app/page";
import { PipelineSteps } from "@/components/analysis/PipelineSteps";
import { LeadGridPlaceholder } from "@/components/ecg/LeadGridPlaceholder";
import { HERO_IMAGE, HERO_IMAGE_NOTE } from "@/components/home/Hero";
import { StatusIndicator } from "@/components/ui/Status";
import { Dropzone } from "@/components/upload/Dropzone";
import { precheckFiles } from "@/lib/api";
import { MEDICAL_DISCLAIMER, PRODUCT } from "@/lib/content";

afterEach(cleanup);

describe("PipelineSteps", () => {
  it("varsayılan durumda hiçbir adımı sürüyor veya tamamlanmış göstermez", () => {
    render(<PipelineSteps />);
    expect(screen.getAllByRole("listitem")).toHaveLength(5);
    expect(screen.queryByText("Sürüyor")).toBeNull();
    expect(screen.queryByText("Tamamlandı")).toBeNull();
  });

  it("verilen gerçek durumları gösterir", () => {
    render(<PipelineSteps states={{ upload: "done", validate: "failed" }} />);
    expect(screen.getByText("Tamamlandı")).toBeTruthy();
    expect(screen.getByText("Başarısız")).toBeTruthy();
  });
});

describe("LeadGridPlaceholder", () => {
  it("12 derivasyon etiketini gösterir ve hiçbir sinyal izi çizmez", () => {
    const { container } = render(<LeadGridPlaceholder />);
    const labels = Array.from(container.querySelectorAll("text")).map((t) => t.textContent);
    expect(labels.sort()).toEqual(["I", "II", "III", "V1", "V2", "V3", "V4", "V5", "V6", "aVF", "aVL", "aVR"].sort());
    // Yalnızca ızgara deseni yolları vardır (pattern içinde); desen dışında path/polyline yoktur.
    const tracePaths = Array.from(container.querySelectorAll("path, polyline")).filter((el) => !el.closest("pattern"));
    expect(tracePaths).toHaveLength(0);
  });
});

describe("Dropzone", () => {
  it("devre dışıyken dosya girişi içermez ve nedenini gösterir", () => {
    const { container } = render(<Dropzone disabled disabledReason="Servis hazır değil." />);
    expect(container.querySelector("input[type=file]")).toBeNull();
    expect(container.firstElementChild?.getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByText("Servis hazır değil.")).toBeTruthy();
  });

  it("etkinken yalnızca .hea ve .dat kabul eden, etiketli bir dosya girişi sunar", () => {
    const { container } = render(<Dropzone onFiles={() => {}} />);
    const input = container.querySelector("input[type=file]");
    expect(input?.getAttribute("accept")).toBe(".hea,.dat");
    expect(screen.getByLabelText(/Dosya seç/)).toBe(input);
  });
});

describe("StatusIndicator", () => {
  it("durum rolüyle duyurulur", () => {
    render(<StatusIndicator tone="pending" label="Servis hazır değil" />);
    expect(screen.getByRole("status").textContent).toContain("Servis hazır değil");
  });
});

describe("Ana sayfa", () => {
  it("ürün adını başlık olarak, ana mesajı, analiz bağlantısını ve tıbbi uyarıyı içerir", () => {
    render(<HomePage />);
    expect(screen.getByRole("heading", { level: 1 }).textContent).toBe(PRODUCT.name);
    expect(screen.getByText(PRODUCT.subtitle)).toBeTruthy();
    expect(screen.getByText(PRODUCT.headline)).toBeTruthy();
    const cta = screen.getByRole("link", { name: /EKG Analizine Başla/ });
    expect(cta.getAttribute("href")).toBe("/analiz");
    expect(screen.getByText(MEDICAL_DISCLAIMER)).toBeTruthy();
  });

  it("açılış görseli dekoratiftir, temsili olduğu belirtilir ve dosyası projede mevcuttur", () => {
    const { container } = render(<HomePage />);
    const img = container.querySelector(`img[src*="hero-ekg-kalp"]`);
    expect(img).not.toBeNull();
    expect(img?.getAttribute("alt")).toBe("");
    expect(screen.getByText(HERO_IMAGE_NOTE)).toBeTruthy();
    const file = join(__dirname, "..", "public", HERO_IMAGE.src);
    expect(existsSync(file)).toBe(true);
  });

  it("sunucu durumunu sorgulamadığı için durum göstermez; yalnızca yerel analiz bilgisini verir", () => {
    render(<HomePage />);
    expect(screen.queryAllByRole("status")).toHaveLength(0);
    expect(screen.getByText(/harici bir servise gönderilmez/)).toBeTruthy();
  });
});

function stubHealth(state: "ready" | "no_model" | "down") {
  const body = { status: "ok", validation_available: true, model_loaded: state === "ready", inference_available: state === "ready" };
  vi.stubGlobal(
    "fetch",
    vi.fn(async () =>
      state === "down" ? Promise.reject(new TypeError("Failed to fetch")) : new Response(JSON.stringify(body), { status: 200 }),
    ),
  );
}

describe("Analiz sayfası (Aşama 4)", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("servis hazırsa dosya girişi sunar ve hiçbir adımı tamamlanmış göstermez", async () => {
    stubHealth("ready");
    const { container } = render(<AnalysisPage />);
    await waitFor(() => expect(container.querySelector("input[type=file]")).not.toBeNull());
    expect(screen.getByText("Analiz servisi hazır")).toBeTruthy();
    expect(screen.queryByText("Tamamlandı")).toBeNull();
    expect(screen.getByText(MEDICAL_DISCLAIMER)).toBeTruthy();
  });

  it("model yüklenmemişse dosya kabul etmez ve bunu açıkça söyler", async () => {
    stubHealth("no_model");
    const { container } = render(<AnalysisPage />);
    await waitFor(() => expect(screen.getByText("Model yüklenemedi")).toBeTruthy());
    expect(container.querySelector("input[type=file]")).toBeNull();
  });

  it("servise ulaşılamazsa dosya kabul etmez", async () => {
    stubHealth("down");
    const { container } = render(<AnalysisPage />);
    await waitFor(() => expect(screen.getByText("Analiz servisine ulaşılamadı")).toBeTruthy());
    expect(container.querySelector("input[type=file]")).toBeNull();
  });
});

describe("precheckFiles (tarayıcı ön denetimi)", () => {
  const f = (name: string, size = 10) => new File([new Uint8Array(size)], name);

  it("geçerli çifti kabul eder", () => {
    expect(precheckFiles([f("rec01.hea"), f("rec01.dat")])).toBeNull();
  });

  it.each([
    [[f("rec01.hea")], "birlikte"],
    [[f("rec01.hea"), f("rec01.csv")], "Desteklenmeyen"],
    [[f("rec01.dat"), f("rec02.dat")], ".hea"],
    [[f("rec01.hea"), f("rec02.dat")], "aynı kayda"],
    [[f("rec01.hea", 10), f("rec01.dat", 1_000_000)], "1 MB"],
    [[f("scan.pdf"), f("rec01.dat")], "Desteklenmeyen"],
  ])("hatalı seçimi reddeder (%#)", (files, fragment) => {
    expect(precheckFiles(files as File[])).toContain(fragment);
  });
});
