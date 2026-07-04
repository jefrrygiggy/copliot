import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { evaluationApi, type ExperimentResult, type ExperimentStrategy } from "@/api/evaluation";
import { PageHeader } from "@/components/ui/PageHeader";
import { StatCard } from "@/components/ui/StatCard";
import { Button } from "@/components/ui/Button";
import { Input } from "@/components/ui/Input";
import { formatPercent } from "@/lib/format";

/* -------------------------------------------------------------------------- */
/* ExperimentPanel                                                            */
/* -------------------------------------------------------------------------- */

function ExperimentPanel() {
  const [question, setQuestion] = useState("");
  const [expandedStrategy, setExpandedStrategy] = useState<string | null>(null);

  const experimentMutation = useMutation({
    mutationFn: (q: string) => evaluationApi.runExperiment(q).then((r) => r.data),
  });

  const result: ExperimentResult | undefined = experimentMutation.data;

  const handleRun = () => {
    const trimmed = question.trim();
    if (!trimmed) return;
    experimentMutation.mutate(trimmed);
  };

  const toggleExpand = (name: string) => {
    setExpandedStrategy((prev) => (prev === name ? null : name));
  };

  return (
    <div className="bg-panel border border-line-soft rounded-md p-4">
      <h3 className="eyebrow mb-3">Run Strategy Comparison</h3>

      <div className="flex items-end gap-3 mb-6">
        <div className="flex-1">
          <Input
            label="Question"
            placeholder="Enter a question to compare strategies…"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") handleRun();
            }}
          />
        </div>
        <Button
          variant="primary"
          size="md"
          onClick={handleRun}
          disabled={experimentMutation.isPending || !question.trim()}
        >
          {experimentMutation.isPending ? "Running…" : "Run Experiment"}
        </Button>
      </div>

      {/* Error */}
      {experimentMutation.isError && (
        <div className="text-body-sm text-red mb-4">
          Failed to run experiment. Please try again.
        </div>
      )}

      {/* Results table */}
      {result && (
        <div>
          <p className="text-body-sm text-ink-tertiary mb-2 font-mono">
            Q: {result.question}
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-body-sm">
              <thead>
                <tr className="border-b border-line-soft text-ink-tertiary text-left">
                  <th className="py-2 pr-4 font-medium">Strategy</th>
                  <th className="py-2 pr-4 font-medium text-right">Latency (ms)</th>
                  <th className="py-2 pr-4 font-medium text-right">Hit Count</th>
                  <th className="py-2 font-medium text-right">Top Score</th>
                </tr>
              </thead>
              <tbody>
                {result.strategies.map((s: ExperimentStrategy) => (
                  <StrategyRow
                    key={s.name}
                    strategy={s}
                    expanded={expandedStrategy === s.name}
                    onToggle={() => toggleExpand(s.name)}
                  />
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {!result && !experimentMutation.isPending && (
        <p className="text-body-sm text-ink-tertiary">
          Run an experiment to compare retrieval strategies.
        </p>
      )}
    </div>
  );
}

function StrategyRow({
  strategy,
  expanded,
  onToggle,
}: {
  strategy: ExperimentStrategy;
  expanded: boolean;
  onToggle: () => void;
}) {
  return (
    <>
      <tr
        className="border-b border-line-soft hover:bg-inset cursor-pointer transition-colors"
        onClick={onToggle}
      >
        <td className="py-2 pr-4 font-mono text-ink-primary">
          {strategy.name}
          <span className="ml-2 text-ink-tertiary text-body-sm">
            {expanded ? "▾" : "▸"}
          </span>
        </td>
        <td className="py-2 pr-4 text-right font-mono">{strategy.latency_ms}</td>
        <td className="py-2 pr-4 text-right font-mono">{strategy.hit_count}</td>
        <td className="py-2 text-right font-mono">
          {strategy.top_score.toFixed(4)}
        </td>
      </tr>
      {expanded && (
        <tr className="bg-inset">
          <td colSpan={4} className="py-3 pr-4">
            <p className="eyebrow mb-2">Top 5 Documents</p>
            {strategy.docs.length === 0 ? (
              <p className="text-body-sm text-ink-tertiary">No documents.</p>
            ) : (
              <div className="space-y-2">
                {strategy.docs.slice(0, 5).map((doc) => (
                  <div
                    key={doc.id}
                    className="border border-line-soft rounded-sm p-3"
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-mono text-body-sm text-ink-secondary">
                        {doc.id}
                      </span>
                      <span className="font-mono text-body-sm text-amber">
                        {doc.score.toFixed(4)}
                      </span>
                    </div>
                    <p className="text-body-sm text-ink-primary line-clamp-3">
                      {doc.content}
                    </p>
                  </div>
                ))}
              </div>
            )}
          </td>
        </tr>
      )}
    </>
  );
}

export default function EvaluationPage() {
  const { data: metrics, isLoading: metricsLoading } = useQuery({
    queryKey: ["eval-metrics"],
    queryFn: () => evaluationApi.getDashboardMetrics().then((r) => r.data),
  });

  const { data: datasets, isLoading: datasetsLoading } = useQuery({
    queryKey: ["eval-datasets"],
    queryFn: () => evaluationApi.listDatasets().then((r) => r.data),
  });

  return (
    <div className="p-8">
      <PageHeader
        title="Evaluation"
        description="RAG quality metrics and evaluation datasets"
      />

      {/* Metrics */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        <StatCard
          label="Faithfulness"
          value={metrics ? formatPercent(metrics.avg_faithfulness) : "—"}
          icon="◉"
        />
        <StatCard
          label="Relevance"
          value={metrics ? formatPercent(metrics.avg_relevance) : "—"}
          icon="◈"
        />
        <StatCard
          label="Context Precision"
          value={metrics ? formatPercent(metrics.avg_context_precision) : "—"}
          icon="◇"
        />
        <StatCard
          label="Context Recall"
          value={metrics ? formatPercent(metrics.avg_context_recall) : "—"}
          icon="◆"
        />
      </div>

      {/* ASCII bar visualization */}
      {metrics && (
        <div className="bg-panel border border-line-soft rounded-md p-4 mb-8">
          <h3 className="eyebrow mb-3">Quality Overview</h3>
          <div className="space-y-2 font-mono text-body-sm">
            <AsciiBar label="Faithfulness" value={metrics.avg_faithfulness} />
            <AsciiBar label="Relevance" value={metrics.avg_relevance} />
            <AsciiBar label="Precision" value={metrics.avg_context_precision} />
            <AsciiBar label="Recall" value={metrics.avg_context_recall} />
          </div>
        </div>
      )}

      {/* Datasets */}
      <h2 className="eyebrow mb-4">Evaluation Datasets</h2>
      {datasetsLoading ? (
        <div className="text-center py-8 text-ink-tertiary">Loading...</div>
      ) : datasets?.length === 0 ? (
        <div className="bg-panel border border-line-soft rounded-md p-8 text-center">
          <p className="text-body-md text-ink-tertiary">No evaluation datasets yet</p>
        </div>
      ) : (
        <div className="space-y-2">
          {datasets?.map((ds) => (
            <div
              key={ds.id}
              className="bg-panel border border-line-soft rounded-md p-4 hover:border-line-strong transition-colors"
            >
              <h3 className="text-heading-md text-ink-primary font-mono text-body-md">{ds.question}</h3>
              <p className="text-body-sm text-ink-secondary mt-0.5">{ds.ground_truth}</p>
            </div>
          ))}
        </div>
      )}

      {/* Experiment: RAG Strategy Comparison */}
      <div className="mt-10">
        <h2 className="eyebrow mb-4">Experiment: Strategy Comparison</h2>
        <ExperimentPanel />
      </div>
    </div>
  );
}

function AsciiBar({ label, value }: { label: string; value: number }) {
  const width = 30;
  const filled = Math.round(value * width);
  const bar = "█".repeat(filled) + "░".repeat(width - filled);
  return (
    <div className="flex items-center gap-3">
      <span className="w-24 text-ink-tertiary text-right">{label}</span>
      <span className="text-amber">{bar}</span>
      <span className="text-ink-secondary w-12 text-right">{formatPercent(value, 0)}</span>
    </div>
  );
}
