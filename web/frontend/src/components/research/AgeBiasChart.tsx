import { AGE_GROUP_BIAS } from "@/lib/content";

/**
 * Araştırmada gözlenen yaşa bağlı sistematik yanlılık (akademik rapor, Tablo 6).
 * Değerler sabittir; bileşen hesap yapmaz. Yön bilgisi renge ek olarak işaret (+/−) ve
 * doğrudan etiketle verilir; tablo karşılığı ekran okuyucular için ayrıca sunulur.
 */
const MAX = 10; // eksen: −10 … +10 yıl

function fmt(v: number) {
  const s = Math.abs(v).toFixed(2).replace(".", ",");
  return v > 0 ? `+${s}` : v < 0 ? `−${s}` : s;
}

export function AgeBiasChart() {
  return (
    <figure>
      <div aria-hidden className="space-y-1.5">
        <div className="grid grid-cols-[3.25rem_1fr_3.5rem] items-center gap-3 pb-1 text-[11px] text-ink-500 num">
          <span />
          <span className="relative h-4">
            <span className="absolute left-0">−10</span>
            <span className="absolute left-1/2 -translate-x-1/2">0</span>
            <span className="absolute right-0">+10 yıl</span>
          </span>
          <span />
        </div>
        {AGE_GROUP_BIAS.map((g) => {
          const pct = (Math.abs(g.bias) / MAX) * 50;
          const over = g.bias > 0;
          return (
            <div key={g.group} className="grid grid-cols-[3.25rem_1fr_3.5rem] items-center gap-3">
              <span className="text-[13px] text-ink-700 num">{g.group}</span>
              <span className="relative h-5">
                <span className="absolute inset-y-0 left-1/2 w-px bg-ink-500" />
                <span
                  className={over ? "absolute inset-y-[3px] left-1/2 rounded-r-sm bg-accent-500" : "absolute inset-y-[3px] right-1/2 rounded-l-sm bg-ink-700"}
                  style={{ width: `${pct}%` }}
                />
              </span>
              <span className="text-right text-[13px] font-medium text-ink-900 num">{fmt(g.bias)}</span>
            </div>
          );
        })}
        <div className="flex flex-wrap gap-x-5 gap-y-1 pt-2 text-xs text-ink-700">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-accent-500" /> Yaşı olduğundan fazla tahmin (+)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm bg-ink-700" /> Olduğundan az tahmin (−)
          </span>
        </div>
      </div>

      {/* sr-only bir kapsayıcıda: tablo düzeni 1 px genişliği yok saydığı için doğrudan <table> üzerine uygulanmaz */}
      <div className="sr-only">
      <table>
        <caption>Yaş grubuna göre ortalama yanlılık (tahmin − gerçek yaş), yıl</caption>
        <thead>
          <tr>
            <th scope="col">Yaş grubu</th>
            <th scope="col">Kayıt sayısı</th>
            <th scope="col">Ortalama yanlılık (yıl)</th>
          </tr>
        </thead>
        <tbody>
          {AGE_GROUP_BIAS.map((g) => (
            <tr key={g.group}>
              <th scope="row">{g.group}</th>
              <td>{g.n}</td>
              <td>{fmt(g.bias)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      </div>

      <figcaption className="mt-3 text-xs leading-relaxed text-ink-500">
        Ortalama yanlılık (tahmin − gerçek yaş). PTB-XL fold 10, önceden kilitlenmiş tek test değerlendirmesi; E01, üç modelin
        ortalaması. Kaynak: akademik rapor, Tablo 6.
      </figcaption>
    </figure>
  );
}
