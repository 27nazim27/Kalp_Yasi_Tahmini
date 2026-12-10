/** Koşullu sınıf adlarını birleştirir (harici bağımlılık olmadan). */
export function cn(...parts: Array<string | false | null | undefined>): string {
  return parts.filter(Boolean).join(" ");
}
