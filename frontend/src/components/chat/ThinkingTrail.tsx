export interface ThinkingStep {
  label: string;
  status: "pending" | "active" | "done" | "error";
  duration?: number;
}

interface ThinkingTrailProps {
  steps: ThinkingStep[];
}

const statusIcons: Record<ThinkingStep["status"], string> = {
  pending: "◇",
  active: "◈",
  done: "◉",
  error: "◌",
};

const statusColors: Record<ThinkingStep["status"], string> = {
  pending: "text-ink-quaternary",
  active: "text-amber animate-breathe",
  done: "text-ok",
  error: "text-err",
};

export function ThinkingTrail({ steps }: ThinkingTrailProps) {
  return (
    <div className="flex flex-col gap-1 py-2">
      {steps.map((step, i) => (
        <div key={i} className={`flex items-center gap-2 text-body-sm ${statusColors[step.status]}`}>
          <span className="font-mono text-[12px] w-4 text-center">{statusIcons[step.status]}</span>
          <span className={step.status === "active" ? "text-ink-primary" : "text-ink-secondary"}>
            {step.label}
          </span>
          {step.duration !== undefined && step.status === "done" && (
            <span className="text-ink-tertiary text-meta ml-auto">
              {step.duration < 1 ? `${Math.round(step.duration * 1000)}ms` : `${step.duration.toFixed(1)}s`}
            </span>
          )}
        </div>
      ))}
    </div>
  );
}
