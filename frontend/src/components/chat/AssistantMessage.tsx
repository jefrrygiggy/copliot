import { CitationChip } from "./CitationChip";
import { ThinkingTrail, type ThinkingStep } from "./ThinkingTrail";

interface Citation {
  index: number;
  source: string;
  score?: number;
}

interface AssistantMessageProps {
  content: string;
  citations?: Citation[];
  thinkingSteps?: ThinkingStep[];
  isStreaming?: boolean;
}

export function AssistantMessage({ content, citations, thinkingSteps, isStreaming }: AssistantMessageProps) {
  return (
    <div className="flex flex-col gap-3 mb-4 max-w-[85%]">
      {/* Thinking trail */}
      {thinkingSteps && thinkingSteps.length > 0 && (
        <div className="bg-inset border border-line-faint rounded-md px-3 py-1">
          <ThinkingTrail steps={thinkingSteps} />
        </div>
      )}

      {/* Message content */}
      <div className="bg-panel border border-line-soft rounded-lg px-4 py-3">
        <div className="text-body-md text-ink-primary whitespace-pre-wrap">
          {content}
          {isStreaming && (
            <span className="inline-block w-2 h-4 bg-amber ml-0.5 animate-caret" />
          )}
        </div>
      </div>

      {/* Citations */}
      {citations && citations.length > 0 && (
        <div className="flex flex-wrap gap-2">
          {citations.map((c) => (
            <CitationChip key={c.index} index={c.index} source={c.source} score={c.score} />
          ))}
        </div>
      )}
    </div>
  );
}
