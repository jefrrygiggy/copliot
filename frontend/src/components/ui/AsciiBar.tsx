/**
 * AsciiBar — render a horizontal bar using █ and ░ characters.
 * Lives in the same visual register as the rest of the product.
 */
export function AsciiBar({
  value,
  max = 1,
  width = 24,
  tone = "amber",
  showValue = false,
  className = "",
}: {
  value: number;
  max?: number;
  width?: number;
  tone?: "amber" | "ink" | "ok" | "warn" | "err";
  showValue?: boolean;
  className?: string;
}) {
  const pct = Math.max(0, Math.min(1, value / max));
  const filled = Math.round(pct * width);
  const empty = width - filled;

  const toneClass = {
    amber: "text-amber",
    ink: "text-ink-secondary",
    ok: "text-ok",
    warn: "text-warn",
    err: "text-err",
  }[tone];

  return (
    <span className={["inline-flex items-baseline gap-2 font-mono text-body-sm", className].join(" ")}>
      <span className={toneClass}>{"█".repeat(filled)}</span>
      <span className="text-ink-quaternary">{"░".repeat(empty)}</span>
      {showValue && (
        <span className="text-ink-secondary tabular-nums">{value.toFixed(2)}</span>
      )}
    </span>
  );
}
