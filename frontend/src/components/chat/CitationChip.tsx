interface CitationChipProps {
  index: number;
  source: string;
  score?: number;
}

export function CitationChip({ index, source, score }: CitationChipProps) {
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 bg-inset border border-line-faint rounded-xs text-meta text-ink-tertiary hover:text-ink-secondary hover:border-line-soft transition-colors cursor-default">
      <span className="text-amber font-mono">[{index}]</span>
      <span className="truncate max-w-[120px]">{source}</span>
      {score !== undefined && (
        <span className="text-ink-quaternary ml-1">{(score * 100).toFixed(0)}%</span>
      )}
    </span>
  );
}
