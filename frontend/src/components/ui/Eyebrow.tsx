import type { ReactNode } from "react";

export function Eyebrow({ symbol = "◇", children }: { symbol?: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline gap-3 text-heading-md text-ink-primary">
      <span className="text-amber font-mono">{symbol}</span>
      <span className="font-display tracking-tight">{children}</span>
    </div>
  );
}
