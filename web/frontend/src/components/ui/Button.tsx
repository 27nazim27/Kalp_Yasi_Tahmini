import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";
import { cn } from "@/lib/cn";

type Variant = "primary" | "secondary" | "ghost" | "accent" | "outlineDark";
type Size = "md" | "lg";

const base =
  "inline-flex items-center justify-center gap-2 rounded-md font-medium whitespace-nowrap transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-60";

const variants: Record<Variant, string> = {
  primary: "bg-ink-900 text-white hover:bg-ink-950 disabled:hover:bg-ink-900",
  secondary: "border border-line-strong bg-surface text-ink-900 hover:border-ink-500 hover:bg-surface-muted",
  ghost: "text-ink-700 hover:bg-surface-muted hover:text-ink-900",
  /* Koyu zemin için: accent-300 üzerinde ink-950 metin 12.2:1 */
  accent: "bg-accent-300 text-ink-950 hover:bg-white focus-visible:outline-white",
  outlineDark: "border border-white/25 text-white hover:border-white/60 hover:bg-white/5 focus-visible:outline-white",
};

const sizes: Record<Size, string> = {
  md: "h-10 px-4 text-sm",
  lg: "h-12 px-5 text-[15px]",
};

type Common = { variant?: Variant; size?: Size; icon?: ReactNode; className?: string; children: ReactNode };

export function buttonClass(variant: Variant = "primary", size: Size = "md", className?: string) {
  return cn(base, variants[variant], sizes[size], className);
}

/** Sayfa içi gezinme için bağlantı görünümlü düğme. */
export function ButtonLink({
  href,
  variant,
  size,
  icon,
  className,
  children,
  ...rest
}: Common & Omit<ComponentProps<typeof Link>, "className" | "children">) {
  return (
    <Link href={href} className={buttonClass(variant, size, className)} {...rest}>
      {children}
      {icon}
    </Link>
  );
}

/** Eylem düğmesi. Henüz etkin olmayan eylemler `disabled` ve açıklamasıyla birlikte kullanılmalıdır. */
export function Button({
  variant,
  size,
  icon,
  className,
  children,
  type = "button",
  ...rest
}: Common & Omit<ComponentProps<"button">, "className" | "children">) {
  return (
    <button type={type} className={buttonClass(variant, size, className)} {...rest}>
      {children}
      {icon}
    </button>
  );
}
