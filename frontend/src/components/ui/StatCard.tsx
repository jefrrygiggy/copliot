import type { ReactNode } from "react";

interface StatCardProps {
  label: string;
  value: string | number;
  icon?: ReactNode;
  trend?: "up" | "down" | "flat";
  trendValue?: string;
}

export function StatCard({ label, value, icon, trend, trendValue }: StatCardProps) {
  const trendColors = {
    up: "text-ok",
    down: "text-err",
    flat: "text-ink-tertiary",
  };

  return (
    <div className="bg-panel border border-line-soft rounded-md p-4 flex flex-col gap-2">
      <div className="flex items-center justify-between">
        <span className="eyebrow">{label}</span>
        {icon && <span className="text-ink-tertiary">{icon}</span>}
      </div>
      <div className="flex items-end gap-2">
        <span className="font-display text-display-md text-ink-primary">{value}</span>
        {trend && trendValue && (
          <span className={`text-body-sm ${trendColors[trend]} mb-1`}>
            {trend === "up" ? "↑" : trend === "down" ? "↓" : "→"} {trendValue}
          </span>
        )}
      </div>
    </div>
  );
}
