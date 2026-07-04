import client from "./client";

export interface MCPTool {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
  risk_level?: string;
  required_permission?: string;
}

export interface MCPServerStatus {
  connected: boolean;
  tools: MCPTool[];
  last_ping: string;
}

export const mcpApi = {
  getStatus: () =>
    client.get<MCPServerStatus>("/mcp/status"),

  listTools: () =>
    client.get<MCPTool[]>("/mcp/tools"),

  callTool: (name: string, args: Record<string, unknown>) =>
    client.post("/mcp/tools/call", { name, arguments: args }),
};
