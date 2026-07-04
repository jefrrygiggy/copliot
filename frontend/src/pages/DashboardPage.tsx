import { useQuery } from "@tanstack/react-query";
import { PageHeader } from "@/components/ui/PageHeader";
import { StatCard } from "@/components/ui/StatCard";
import { documentsApi } from "@/api/documents";
import { chatApi } from "@/api/chat";
import { gapsApi } from "@/api/gaps";
import { evaluationApi } from "@/api/evaluation";

export default function DashboardPage() {
  const { data: docs } = useQuery({
    queryKey: ["dashboard-docs"],
    queryFn: () => documentsApi.list(1, 1).then((r) => r.data),
  });

  const { data: sessions } = useQuery({
    queryKey: ["dashboard-sessions"],
    queryFn: () => chatApi.listSessions().then((r) => r.data),
  });

  const { data: gaps } = useQuery({
    queryKey: ["dashboard-gaps"],
    queryFn: () => gapsApi.list(1, 1).then((r) => r.data),
  });

  const { data: metrics } = useQuery({
    queryKey: ["dashboard-eval-metrics"],
    queryFn: () => evaluationApi.getDashboardMetrics().then((r) => r.data),
  });

  return (
    <div className="p-8">
      <PageHeader
        title="Dashboard"
        description="Overview of your knowledge system"
      />

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          label="Documents"
          value={docs?.length ?? 0}
          icon="◆"
        />
        <StatCard
          label="Chat Sessions"
          value={sessions?.length ?? 0}
          icon="◇"
        />
        <StatCard
          label="Knowledge Gaps"
          value={gaps?.length ?? 0}
          icon="◊"
        />
        <StatCard
          label="Faithfulness"
          value={metrics?.avg_faithfulness != null ? `${(metrics.avg_faithfulness * 100).toFixed(1)}%` : "—"}
          icon="◉"
        />
      </div>

      {/* Recent activity placeholder */}
      <div className="mt-8">
        <h2 className="eyebrow mb-4">Recent Activity</h2>
        <div className="bg-panel border border-line-soft rounded-md p-6 text-center">
          <p className="text-body-md text-ink-tertiary">
            Activity feed will appear here as you use the system
          </p>
        </div>
      </div>
    </div>
  );
}
