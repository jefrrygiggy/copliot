import { useState, type FormEvent } from "react";
import { PageHeader } from "@/components/ui/PageHeader";
import { Button } from "@/components/ui/Button";
import { Input } from "@/components/ui/Input";
import { StatusDot } from "@/components/ui/StatusDot";
import { AsciiBar } from "@/components/ui/AsciiBar";
import { MetaStrip, MetaItem } from "@/components/ui/MetaStrip";
import { createChatStream } from "@/lib/sse";

interface PipelineStep {
  name: string;
  status: "pending" | "active" | "done" | "error";
  duration?: number;
  details?: Record<string, unknown>;
}

export default function RAGDebugPage() {
  const [question, setQuestion] = useState("");
  const [sessionId] = useState("debug-session");
  const [answer, setAnswer] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [steps, setSteps] = useState<PipelineStep[]>([
    { name: "intent_analysis", status: "pending" },
    { name: "retrieval", status: "pending" },
    { name: "document_grading", status: "pending" },
    { name: "query_rewrite", status: "pending" },
    { name: "answer_generation", status: "pending" },
    { name: "faithfulness_check", status: "pending" },
  ]);
  const [retrievedDocs, setRetrievedDocs] = useState<{ id: string; content: string; score: number }[]>([]);
  const [metrics, setMetrics] = useState<{ duration: number; tokens: number; docs: number } | null>(null);

  const handleDebug = async (e: FormEvent) => {
    e.preventDefault();
    if (!question.trim() || isStreaming) return;

    setAnswer("");
    setIsStreaming(true);
    setRetrievedDocs([]);
    setMetrics(null);
    setSteps((prev) => prev.map((s) => ({ ...s, status: "pending", duration: undefined, details: undefined })));

    await createChatStream(sessionId, question, {
      onMessage: (data) => {
        try {
          const parsed = JSON.parse(data);
          // Backend wraps events as {"event": "<type>", "data": {...}}
          const eventType = parsed.event ?? parsed.type;
          const eventData = parsed.data ?? parsed;

          if (eventType === "step") {
            setSteps((prev) =>
              prev.map((s) =>
                s.name === eventData.name
                  ? { ...s, status: eventData.status, duration: eventData.duration, details: eventData.details }
                  : s
              )
            );
          } else if (eventType === "citations") {
            setRetrievedDocs(eventData.citations ?? eventData.sources ?? []);
          } else if (eventType === "token") {
            setAnswer((prev) => prev + (eventData.content ?? eventData.text ?? ""));
          } else if (eventType === "done") {
            if (eventData.metrics) setMetrics(eventData.metrics);
          }
        } catch {
          setAnswer((prev) => prev + data);
        }
      },
      onClose: () => setIsStreaming(false),
      onError: () => setIsStreaming(false),
    });
  };

  const doneSteps = steps.filter((s) => s.status === "done").length;

  return (
    <div className="p-8">
      <PageHeader
        title="RAG Pipeline Debug"
        description="Inspect each step of the retrieval-augmented generation pipeline"
      />

      {/* Input */}
      <form onSubmit={handleDebug} className="flex gap-3 mb-6">
        <Input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question to debug the RAG pipeline..."
          className="flex-1"
        />
        <Button type="submit" disabled={isStreaming}>
          {isStreaming ? "Running..." : "Run"}
        </Button>
      </form>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Pipeline trace */}
        <div className="bg-panel border border-line-soft rounded-md p-4">
          <h3 className="eyebrow mb-3">Pipeline Trace</h3>
          <div className="space-y-2">
            {steps.map((step) => (
              <div
                key={step.name}
                className="flex items-center gap-3 py-1.5 px-2 rounded-sm hover:bg-elevated/30"
              >
                <StatusDot
                  tone={
                    step.status === "active"
                      ? "active"
                      : step.status === "done"
                      ? "done"
                      : step.status === "error"
                      ? "err"
                      : "idle"
                  }
                >
                  {step.name.replace(/_/g, " ")}
                </StatusDot>
                {step.duration !== undefined && step.status === "done" && (
                  <span className="text-meta text-ink-quaternary ml-auto tabular-nums">
                    {step.duration < 1
                      ? `${Math.round(step.duration * 1000)}ms`
                      : `${step.duration.toFixed(2)}s`}
                  </span>
                )}
              </div>
            ))}
          </div>

          {/* Progress bar */}
          <div className="mt-4 pt-4 border-t border-line-faint">
            <div className="flex items-center justify-between text-meta text-ink-tertiary mb-2">
              <span>Progress</span>
              <span className="tabular-nums">
                {doneSteps}/{steps.length}
              </span>
            </div>
            <AsciiBar value={doneSteps} max={steps.length} width={40} tone="amber" />
          </div>

          {/* Metrics */}
          {metrics && (
            <div className="mt-4 pt-4 border-t border-line-faint">
              <MetaStrip>
                <MetaItem icon="◷">{metrics.duration.toFixed(2)}s</MetaItem>
                <MetaItem icon="∴">{metrics.tokens} tokens</MetaItem>
                <MetaItem icon="▸">{metrics.docs} docs</MetaItem>
              </MetaStrip>
            </div>
          )}
        </div>

        {/* Output */}
        <div className="bg-panel border border-line-soft rounded-md p-4 flex flex-col">
          <h3 className="eyebrow mb-3">Generated Answer</h3>
          <div className="flex-1 min-h-[200px] bg-inset rounded-sm p-3 text-body-md text-ink-primary">
            {answer || (
              <span className="text-ink-quaternary italic">
                {isStreaming ? "Generating..." : "Answer will appear here"}
              </span>
            )}
            {isStreaming && <span className="inline-block w-2 h-4 bg-amber ml-0.5 animate-caret" />}
          </div>
        </div>
      </div>

      {/* Retrieved documents */}
      {retrievedDocs.length > 0 && (
        <div className="mt-6 bg-panel border border-line-soft rounded-md p-4">
          <h3 className="eyebrow mb-3">Retrieved Documents ({retrievedDocs.length})</h3>
          <div className="space-y-2">
            {retrievedDocs.map((doc) => (
              <div key={doc.id} className="bg-inset rounded-sm p-3 flex gap-3">
                <div className="flex-shrink-0 w-12 text-right">
                  <span className="font-mono text-meta text-ink-quaternary">score</span>
                  <div className="font-mono text-amber text-body-sm tabular-nums">
                    {doc.score.toFixed(3)}
                  </div>
                </div>
                <p className="flex-1 text-body-sm text-ink-secondary">{doc.content}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
