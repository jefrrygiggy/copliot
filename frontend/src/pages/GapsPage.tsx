import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { gapsApi, type KnowledgeGap } from "@/api/gaps";
import { PageHeader } from "@/components/ui/PageHeader";
import { StatusDot } from "@/components/ui/StatusDot";
import { formatRelativeTime, formatNumber } from "@/lib/format";

const statusTones: Record<string, "idle" | "active" | "done" | "warn" | "err"> = {
  OPEN: "warn",
  PROCESSING: "active",
  RESOLVED: "done",
};

export default function GapsPage() {
  const queryClient = useQueryClient();

  const { data, isLoading } = useQuery({
    queryKey: ["gaps"],
    queryFn: () => gapsApi.list().then((r) => r.data),
  });

  const resolveMutation = useMutation({
    mutationFn: (id: string) => gapsApi.resolve(id),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["gaps"] }),
  });

  return (
    <div className="p-8">
      <PageHeader
        title="Knowledge Gaps"
        description="Topics where the system lacks sufficient knowledge"
      />

      {isLoading ? (
        <div className="text-center py-12 text-ink-tertiary">Loading...</div>
      ) : !data || data.length === 0 ? (
        <div className="bg-panel border border-line-soft rounded-md p-12 text-center">
          <span className="font-display text-display-lg text-ink-quaternary">◊</span>
          <p className="text-body-lg text-ink-tertiary mt-2">No knowledge gaps detected</p>
          <p className="text-body-sm text-ink-quaternary mt-1">
            Gaps are identified when users ask questions the system can't answer well
          </p>
        </div>
      ) : (
        <div className="space-y-3">
          {data?.map((gap) => (
            <div
              key={gap.id}
              className="bg-panel border border-line-soft rounded-md p-4 hover:border-line-strong transition-colors"
            >
              <div className="flex items-start justify-between gap-4">
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 mb-1">
                    <h3 className="text-heading-md text-ink-primary">{gap.question}</h3>
                    <span className="text-meta uppercase text-ink-tertiary">
                      {gap.gap_type}
                    </span>
                  </div>
                  <div className="flex items-center gap-4 text-meta text-ink-tertiary">
                    <span>Queried {formatNumber(gap.frequency)}×</span>
                    <span>{formatRelativeTime(gap.created_at)}</span>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <StatusDot tone={statusTones[gap.status] ?? "idle"}>{gap.status}</StatusDot>
                  {gap.status !== "RESOLVED" && (
                    <button
                      onClick={() => resolveMutation.mutate(gap.id)}
                      className="text-meta text-ink-tertiary hover:text-ink-primary transition-colors"
                    >
                      ✓ Resolve
                    </button>
                  )}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
