/**
 * MetaStrip — the small line under each AI message:
 *   ◷ 2.3s    ∴ 0.91 faith    ▸ 18 → 4    ⤴ View pipeline
 */
import type { ReactNode } from "react";

export function MetaStrip({ children }: { children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-x-6 gap-y-1 font-mono text-meta uppercase text-ink-tertiary">
      {children}
    </div>
  );
}

export function MetaItem({
  icon,
  children,
  tone = "default",
}: {
  icon: string;
  children: ReactNode;
  tone?: "default" | "warn" | "ok";
}) {
  const toneClass = {
    default: "text-ink-tertiary",
    warn: "text-warn",
    ok: "text-ok",
  }[tone];
  return (
    <span className={["inline-flex items-center gap-1.5", toneClass].join(" ")}>
      <span className="text-amber">{icon}</span>
      <span className="tabular-nums">{children}</span>
    </span>
  );
}
