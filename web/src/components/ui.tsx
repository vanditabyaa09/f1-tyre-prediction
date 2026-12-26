import type { ReactNode } from "react";
import type { Compound } from "@/lib/types";

export const TYRE_COLOR: Record<Compound, string> = { SOFT: "#C8102E", MEDIUM: "#A88400", HARD: "#3A7CC8" };
export const TYRE_TINT: Record<Compound, string> = { SOFT: "#FBE7EA", MEDIUM: "#F6EFD6", HARD: "#E6EFF9" };

export function Label({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <span className={`font-mono text-xs tracking-wide text-muted ${className}`}>{children}</span>;
}

export function Panel({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <div className={`border-[1.5px] border-ink bg-panel ${className}`}>{children}</div>;
}

export function SectionHeader({ id, title, fig }: { id?: string; title: string; fig: string }) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 border-b-[1.5px] border-ink pb-3">
      <h2 id={id} className="text-[clamp(28px,3vw,36px)] font-bold leading-tight scroll-mt-6">
        {title}
      </h2>
      <span className="font-mono text-xs tracking-wide text-accent-text">{fig}</span>
    </div>
  );
}

export function TyreIcon({ compound, size = 24 }: { compound: Compound; size?: number }) {
  return (
    <span
      aria-hidden="true"
      className="inline-flex shrink-0 items-center justify-center rounded-full bg-white font-mono font-medium text-ink"
      style={{ width: size, height: size, border: `3px solid ${TYRE_COLOR[compound]}`, fontSize: size / 2 }}
    >
      {compound[0]}
    </span>
  );
}
