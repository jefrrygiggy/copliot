import type { ReactNode } from "react";

type Tone = "idle" | "active" | "done" | "warn" | "err";

const symbols: Record<Tone, string> = {
  idle: "◇",
  active: "◈",
  done: "◇",
  warn: "◉",
  err: "◌",
};

const toneClass: Record<Tone, string> = {
  idle: "text-ink-quaternary",
  active: "text-amber animate-breathe",
  done: "text-amber-quiet",
  warn: "text-warn",
  err: "text-err",
};

export function StatusDot({ tone = "idle", children }: { tone?: Tone; children?: ReactNode }) {
  return (
    <span className={["inline-flex items-center gap-2 text-body-sm", toneClass[tone]].join(" ")}>
      <span aria-hidden className="font-mono text-[13px] leading-none">
        {symbols[tone]}
      </span>
      {children && <span className={tone === "active" ? "text-ink-primary" : "text-ink-secondary"}>{children}</span>}
    </span>
  );
}
