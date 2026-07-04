import { useQuery } from "@tanstack/react-query";
import { mcpApi, type MCPTool } from "@/api/mcp";
import { PageHeader } from "@/components/ui/PageHeader";
import { StatusDot } from "@/components/ui/StatusDot";

export default function MCPPage() {
  const { data: status, isLoading } = useQuery({
    queryKey: ["mcp-status"],
    queryFn: () => mcpApi.getStatus().then((r) => r.data),
  });

  return (
    <div className="p-8">
      <PageHeader
        title="MCP Tools"
        description="Model Context Protocol tool server status"
      />

      {isLoading ? (
        <div className="text-center py-12 text-ink-tertiary">Loading...</div>
      ) : (
        <>
          {/* Connection status */}
          <div className="bg-panel border border-line-soft rounded-md p-4 mb-6">
            <div className="flex items-center gap-3">
              <StatusDot tone={status?.connected ? "done" : "err"}>
                {status?.connected ? "Connected" : "Disconnected"}
              </StatusDot>
              {status?.last_ping && (
                <span className="text-meta text-ink-quaternary">
                  Last ping: {new Date(status.last_ping).toLocaleTimeString()}
                </span>
              )}
            </div>
          </div>

          {/* Tools list */}
          <h2 className="eyebrow mb-4">Available Tools</h2>
          {status && status.tools && status.tools.length === 0 ? (
            <div className="bg-panel border border-line-soft rounded-md p-8 text-center">
              <p className="text-body-md text-ink-tertiary">No tools available</p>
            </div>
          ) : (
            <div className="space-y-2">
              {status?.tools.map((tool) => (
                <ToolCard key={tool.name} tool={tool} />
              ))}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function ToolCard({ tool }: { tool: MCPTool }) {
  return (
    <div className="bg-panel border border-line-soft rounded-md p-4 hover:border-line-strong transition-colors">
      <div className="flex items-start gap-3">
        <span className="font-mono text-amber text-[14px] mt-0.5">◌</span>
        <div className="flex-1 min-w-0">
          <h3 className="text-heading-md text-ink-primary font-mono">{tool.name}</h3>
          <p className="text-body-sm text-ink-secondary mt-1">{tool.description}</p>
          {tool.parameters && Object.keys(tool.parameters).length > 0 && (
            <details className="mt-2">
              <summary className="text-meta text-ink-tertiary cursor-pointer hover:text-ink-secondary">
                Parameters
              </summary>
              <pre className="mt-2 text-body-sm text-ink-quaternary bg-inset rounded-sm p-3 overflow-x-auto">
                {JSON.stringify(tool.parameters, null, 2)}
              </pre>
            </details>
          )}
        </div>
      </div>
    </div>
  );
}
