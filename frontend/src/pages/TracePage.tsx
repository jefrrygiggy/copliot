import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { PageHeader } from "@/components/ui/PageHeader";
import { StatusDot } from "@/components/ui/StatusDot";
import { tracesApi, type Trace, type TraceStep } from "@/api/traces";

function formatMs(ms: number): string {
  if (ms < 1) return `${Math.round(ms * 1000)}µs`;
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function formatTimestamp(ts: number): string {
  return new Date(ts * 1000).toLocaleString();
}

function StepWaterfall({ steps, totalMs }: { steps: TraceStep[]; totalMs: number }) {
  if (!steps.length || totalMs <= 0) return null;
  const baseTime = steps[0].started_at;

  return (
    <div className="space-y-1">
      {steps.map((step, i) => {
        const startPct = ((step.started_at - baseTime) * 1000 / totalMs) * 100;
        const widthPct = Math.max((step.latency_ms / totalMs) * 100, 2);
        return (
          <div key={i} className="flex items-center gap-2 text-xs">
            <span className="w-32 text-right text-ink-tertiary truncate font-mono">{step.name}</span>
            <div className="flex-1 relative h-5 bg-inset rounded-sm overflow-hidden">
              <div
                className={`absolute h-full rounded-sm ${step.error ? "bg-red-500/40" : "bg-amber/40"}`}
                style={{ left: `${startPct}%`, width: `${widthPct}%` }}
              />
            </div>
            <span className="w-16 text-right font-mono text-ink-quaternary tabular-nums">
              {formatMs(step.latency_ms)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function TraceDetail({ trace }: { trace: Trace }) {
  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="bg-panel border border-line-soft rounded-md p-4">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
          <div>
            <span className="text-ink-quaternary">Engine</span>
            <div className="font-mono text-amber">{trace.engine}</div>
          </div>
          <div>
            <span className="text-ink-quaternary">Total Latency</span>
            <div className="font-mono text-ink-primary">{formatMs(trace.total_latency_ms)}</div>
          </div>
          <div>
            <span className="text-ink-quaternary">Steps</span>
            <div className="font-mono text-ink-primary">{trace.steps.length}</div>
          </div>
          <div>
            <span className="text-ink-quaternary">Time</span>
            <div className="text-ink-secondary text-xs">{formatTimestamp(trace.started_at)}</div>
          </div>
        </div>
      </div>

      {/* Question */}
      <div className="bg-panel border border-line-soft rounded-md p-4">
        <h3 className="text-xs font-mono text-ink-quaternary uppercase tracking-wider mb-2">Question</h3>
        <p className="text-body-md text-ink-primary">{trace.question}</p>
      </div>

      {/* Waterfall */}
      <div className="bg-panel border border-line-soft rounded-md p-4">
        <h3 className="text-xs font-mono text-ink-quaternary uppercase tracking-wider mb-3">Latency Waterfall</h3>
        <StepWaterfall steps={trace.steps} totalMs={trace.total_latency_ms} />
      </div>

      {/* Step Details */}
      <div className="bg-panel border border-line-soft rounded-md p-4">
        <h3 className="text-xs font-mono text-ink-quaternary uppercase tracking-wider mb-3">Step Details</h3>
        <div className="space-y-2">
          {trace.steps.map((step, i) => (
            <details key={i} className="bg-inset rounded-sm">
              <summary className="flex items-center gap-3 p-3 cursor-pointer">
                <StatusDot tone={step.error ? "err" : "done"} />
                <span className="font-mono text-sm text-ink-primary">{step.name}</span>
                <span className="ml-auto text-xs font-mono text-ink-quaternary tabular-nums">{formatMs(step.latency_ms)}</span>
              </summary>
              <div className="px-3 pb-3 space-y-2">
                <div>
                  <span className="text-xs text-ink-quaternary">Input</span>
                  <pre className="text-xs text-ink-secondary bg-panel p-2 rounded mt-1 overflow-x-auto">
                    {JSON.stringify(step.input, null, 2)}
                  </pre>
                </div>
                <div>
                  <span className="text-xs text-ink-quaternary">Output</span>
                  <pre className="text-xs text-ink-secondary bg-panel p-2 rounded mt-1 overflow-x-auto">
                    {JSON.stringify(step.output, null, 2)}
                  </pre>
                </div>
                {step.error && (
                  <div>
                    <span className="text-xs text-red-400">Error</span>
                    <pre className="text-xs text-red-300 bg-panel p-2 rounded mt-1">{step.error}</pre>
                  </div>
                )}
              </div>
            </details>
          ))}
        </div>
      </div>
    </div>
  );
}

export default function TracePage() {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const { data: traces, isLoading } = useQuery({
    queryKey: ["traces"],
    queryFn: () => tracesApi.list().then((r) => r.data.traces),
    refetchInterval: 10000,
  });

  const { data: selectedTrace } = useQuery({
    queryKey: ["trace", selectedId],
    queryFn: () => tracesApi.get(selectedId!).then((r) => r.data.trace),
    enabled: !!selectedId,
  });

  return (
    <div className="p-8">
      <PageHeader title="RAG Traces" description="Inspect retrieval, rerank, and generation latency for each query" />

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Trace list */}
        <div className="bg-panel border border-line-soft rounded-md p-4 lg:col-span-1 max-h-[80vh] overflow-y-auto">
          <h3 className="text-xs font-mono text-ink-quaternary uppercase tracking-wider mb-3">
            Recent Traces ({traces?.length ?? 0})
          </h3>
          {isLoading ? (
            <p className="text-ink-quaternary text-sm">Loading...</p>
          ) : (
            <div className="space-y-1">
              {(traces ?? []).map((t) => (
                <button
                  key={t.trace_id}
                  onClick={() => setSelectedId(t.trace_id)}
                  className={`w-full text-left p-2 rounded-sm text-sm transition-colors ${
                    selectedId === t.trace_id
                      ? "bg-elevated border border-line-soft"
                      : "hover:bg-elevated/50"
                  }`}
                >
                  <div className="text-ink-primary truncate">{t.question}</div>
                  <div className="flex items-center gap-2 mt-1">
                    <span className="text-xs font-mono text-amber">{t.engine}</span>
                    <span className="text-xs font-mono text-ink-quaternary tabular-nums">
                      {formatMs(t.total_latency_ms)}
                    </span>
                    <span className="text-xs text-ink-quaternary ml-auto">
                      {formatTimestamp(t.started_at)}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Trace detail */}
        <div className="lg:col-span-2">
          {selectedTrace ? (
            <TraceDetail trace={selectedTrace} />
          ) : (
            <div className="bg-panel border border-line-soft rounded-md p-8 text-center text-ink-quaternary">
              Select a trace to view details
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
