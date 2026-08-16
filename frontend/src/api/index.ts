import { api, rootApi, type TokenResponse } from "./client";

export interface User { id: string; username: string; email: string; department_id: string | null; status: number; roles: string[]; permissions: string[] }
export interface AdminUser extends User { role_ids: string[] }
export interface AccessRole { id: string; code: string; name: string; description: string | null; permission_ids: string[] }
export interface AccessPermission { id: string; code: string; name: string }
export interface AccessDepartment { id: string; name: string; description: string | null }
export interface AccessCatalog { roles: AccessRole[]; permissions: AccessPermission[]; departments: AccessDepartment[] }
export interface DocumentACL { document_id: string; department_ids: string[]; role_ids: string[] }
export type DocumentVisibility = "public" | "department" | "role";
export interface ChatSession { id: string; title: string; summary: string; strategy: string | null; created_at: string | null; updated_at: string | null }
export interface ChatMessage { id: string; session_id: string; role: "user" | "assistant" | string; content: string; token_count: number; created_at: string | null; feedback?: "positive" | "negative" | null; feedback_reason?: string | null }
export interface DocumentItem { id: string; title: string; filename: string; file_size: number; file_type: string; status: string; created_at: string | null }
export interface Gap {
  id: string; question: string; gap_type: string; frequency: number; status: string; created_at: string | null; updated_at: string | null;
  question_count: number; failure_count: number; failure_rate: number; business_weight: number; priority_score: number;
  category: string; assigned_to: string | null; remediation_document_id: string | null; remediation_document_version: number | null;
  remediation_ground_truth: string | null; verification_requested_by: string | null; verification_requested_at: string | null;
  evaluation_dataset_id: string | null; baseline_score: number | null; baseline_metrics: Record<string, number> | null;
  latest_score: number | null; latest_metrics: Record<string, number> | null; target_score: number; min_improvement: number;
  verification_attempts: number; resolution_notes: string | null; last_evaluation_error: string | null;
  last_evaluated_at: string | null; resolved_at: string | null;
}
export interface GapStats { total?: number; open?: number; archived?: number; avg_priority_score?: number; unresolved?: number; resolved?: number; by_type?: Record<string, number>; [key: string]: unknown }
export interface GapVerification { gap_id: string; category: string; evaluated_count: number; baseline_score: number; latest_score: number; improvement: number; target_score: number; archived: boolean; status: string }
export interface GapRemediationPlan { gap_id: string; document_id: string; document_version: number; baseline_score: number; baseline_metrics: Record<string, number>; status: string; queued: boolean }
export interface GapOccurrence { id: string; source_type: string; source_id: string | null; user_id: string | null; question: string; answer_snapshot: string | null; reason: string | null; details: Record<string, unknown> | null; created_at: string | null }
export interface GapEvaluationRecord { id: string; run_phase: string; recall_at_k: number; mrr: number; faithfulness: number; context_precision: number; answer_relevancy: number; completeness: number; judge_reasoning: string | null; created_at: string | null }
export interface GapDetail { gap: Gap; occurrences: GapOccurrence[]; evaluation_records: GapEvaluationRecord[] }
export interface EvalDataset { id: string; question: string; ground_truth: string; expected_documents: Record<string, unknown>[] }
export interface EvalRecord { id: string; dataset_id: string; recall_at_k: number; mrr: number; faithfulness: number; context_precision: number; answer_relevancy: number; completeness: number; judge_reasoning?: string; llm_judge_scores?: Record<string, unknown> }
export interface EvalDashboard { recall_at_5: number; mrr: number; faithfulness: number; context_precision: number; answer_relevancy: number; completeness: number; total_evaluations: number }
export interface RAGResponse { answer: string; sources: Record<string, unknown>[]; faithfulness: number; intent: string; trace_id: string | null; engine: string }
export interface RAGStats { cache: Record<string, unknown>; tokens: { total: number; prompt: number; completion: number }; queries: { total: number; avg_latency_ms: number } }
export interface HealthComponent { status: string; latency_ms?: number; error?: string }
export interface ReadinessStatus { status: string; components: Record<string, HealthComponent> }
export interface RuntimeSetting { key: string; value: unknown; default: unknown; value_type: string; description: string; version: number; choices: string[] | null; minimum: number | null; maximum: number | null }
export interface ToolDefinition { name?: string; tool_name?: string; description?: string; parameters?: Record<string, unknown>; input_schema?: Record<string, unknown>; [key: string]: unknown }
export interface MCPStatus { connected: boolean; tools: ToolDefinition[]; last_ping: string }
export interface TraceSummary { trace_id?: string; id?: string; session_id?: string; question?: string; query?: string; total_latency_ms?: number; created_at?: string; timestamp?: string; started_at?: string | number; engine?: string; steps?: TraceStep[]; [key: string]: unknown }
export interface TraceStep { name?: string; node?: string; latency_ms?: number; started_at?: string | number; input?: unknown; output?: unknown; error?: string | null; [key: string]: unknown }
export interface AgentApproval { id: string; session_id: string; requester_id: string; question: string; payload: Record<string, unknown>; status: "pending" | "approved" | "rejected" | "completed" | "failed"; approver_id: string | null; reason: string | null; result_answer: string | null; result_message_id: string | null; created_at: string | null; updated_at: string | null }

export const authApi = {
  login: async (username: string, password: string) => (await api.post<TokenResponse>("/auth/login", { username, password })).data,
  me: async () => (await api.get<User>("/users/me")).data,
  logout: async () => (await api.post("/auth/logout")).data,
  changePassword: async (currentPassword: string, newPassword: string, confirmPassword: string) =>
    api.put("/users/me/password", { current_password: currentPassword, new_password: newPassword, confirm_password: confirmPassword }),
};

export const accessApi = {
  users: async () => (await api.get<AdminUser[]>("/users/")).data,
  catalog: async () => (await api.get<AccessCatalog>("/users/access/catalog")).data,
  createUser: async (body: { username: string; email: string; password: string; role_ids: string[]; department_id: string | null; status: number }) =>
    (await api.post<AdminUser>("/users/", body)).data,
  updateUser: async (id: string, body: { role_ids: string[]; department_id: string | null; status: number }) =>
    (await api.put<AdminUser>(`/users/${id}/access`, body)).data,
  updateRolePermissions: async (roleId: string, permissionIds: string[]) =>
    (await api.put<AccessRole>(`/users/roles/${roleId}/permissions`, { permission_ids: permissionIds })).data,
};

export const settingsApi = {
  list: async () => (await api.get<{ settings: RuntimeSetting[] }>("/settings")).data.settings,
  update: async (updates: { key: string; value: unknown; expected_version: number }[]) =>
    (await api.patch<{ settings: RuntimeSetting[] }>("/settings", { updates })).data.settings,
};

export const chatApi = {
  sessions: async () => (await api.get<ChatSession[]>("/chat/sessions")).data,
  createSession: async (title: string, strategy?: string | null) => (await api.post<ChatSession>("/chat/sessions", { title, strategy: strategy ?? null })).data,
  updateSessionStrategy: async (id: string, strategy: string | null) => (await api.put<ChatSession>(`/chat/sessions/${id}/strategy`, { strategy })).data,
  deleteSession: async (id: string) => api.delete(`/chat/sessions/${id}`),
  messages: async (id: string) => (await api.get<ChatMessage[]>(`/chat/sessions/${id}/messages`, { params: { limit: 100 } })).data,
  feedback: async (messageId: string, sentiment: "positive" | "negative", reason?: string | null) =>
    (await api.post<{ status: string; sentiment: "positive" | "negative"; reason: string | null; gap_created: boolean }>(`/chat/messages/${messageId}/feedback`, { sentiment, reason: reason ?? null })).data,
};

export const approvalApi = {
  list: async (status?: string) => (await api.get<AgentApproval[]>("/agent-approvals", { params: { status: status || undefined } })).data,
  get: async (id: string) => (await api.get<AgentApproval>(`/agent-approvals/${id}`)).data,
  decide: async (id: string, decision: "approve" | "reject", reason?: string | null) =>
    (await api.post<AgentApproval>(`/agent-approvals/${id}/decision`, { decision, reason: reason || null }, { timeout: 180_000 })).data,
};

export const documentApi = {
  list: async (limit = 100) => (await api.get<DocumentItem[]>("/documents", { params: { offset: 0, limit } })).data,
  upload: async (
    file: File,
    title: string | undefined,
    visibility: DocumentVisibility,
    departmentIds: string[] = [],
    roleIds: string[] = [],
  ) => {
    const form = new FormData(); form.append("file", file); if (title) form.append("title", title);
    form.append("visibility", visibility);
    departmentIds.forEach((id) => form.append("department_ids", id));
    roleIds.forEach((id) => form.append("role_ids", id));
    return (await api.post<{ document_id: string; status: string }>("/documents/upload", form)).data;
  },
  remove: async (id: string) => api.delete(`/documents/${id}`),
  retry: async (id: string) => (await api.post(`/documents/${id}/retry`)).data,
  reprocess: async (id: string) => (await api.post(`/documents/${id}/reprocess`)).data,
  getAcl: async (id: string) => (await api.get<DocumentACL>(`/documents/${id}/acl`)).data,
  updateAcl: async (id: string, departmentIds: string[], roleIds: string[]) =>
    (await api.put(`/documents/${id}/acl`, { department_ids: departmentIds, role_ids: roleIds })).data,
};

export const gapApi = {
  list: async (status?: string) => (await api.get<Gap[]>("/gaps", { params: { status: status || undefined, size: 100 } })).data,
  top: async (limit = 5) => (await api.get<Gap[]>("/gaps/top", { params: { limit } })).data,
  stats: async () => (await api.get<GapStats>("/gaps/statistics")).data,
  detail: async (id: string) => (await api.get<GapDetail>(`/gaps/${id}/detail`)).data,
  resolve: async (id: string) => (await api.post(`/gaps/${id}/resolve`)).data,
  triage: async (id: string, body: { business_weight: number; category: string; target_score: number; min_improvement: number; assigned_to?: string | null }) =>
    (await api.post<Gap>(`/gaps/${id}/triage`, body)).data,
  verify: async (id: string, body: { document_id: string; ground_truth: string }) =>
    (await api.post<GapVerification>(`/gaps/${id}/verify`, body, { timeout: 180_000 })).data,
  prepareRemediation: async (id: string, body: { document_id: string; ground_truth: string }) =>
    (await api.post<GapRemediationPlan>(`/gaps/${id}/remediation`, body, { timeout: 180_000 })).data,
};

export const evaluationApi = {
  dashboard: async () => (await api.get<EvalDashboard>("/evaluation/dashboard")).data,
  datasets: async () => (await api.get<EvalDataset[]>("/evaluation/datasets")).data,
  history: async () => (await api.get<EvalRecord[]>("/evaluation/history", { params: { limit: 30 } })).data,
  createDataset: async (question: string, groundTruth: string) => (await api.post<EvalDataset>("/evaluation/datasets", { question, ground_truth: groundTruth, expected_documents: [] })).data,
  run: async () => (await api.post<{ total: number; records: EvalRecord[] }>("/evaluation/run")).data,
};

export const ragApi = {
  query: async (sessionId: string, question: string, strategy?: string) => (await api.post<RAGResponse>("/rag/query", { session_id: sessionId, question }, { params: { strategy: strategy || undefined }, timeout: 120_000 })).data,
  stats: async () => (await api.get<RAGStats>("/rag/stats")).data,
  traces: async () => (await api.get<{ traces: TraceSummary[] }>("/rag/traces", { params: { limit: 50 } })).data.traces,
  trace: async (id: string) => (await api.get<{ trace: TraceSummary }>(`/rag/traces/${id}`)).data.trace,
};

export const mcpApi = {
  status: async () => (await api.get<MCPStatus>("/mcp/status")).data,
  tools: async () => (await api.get<{ tools: ToolDefinition[] }>("/mcp/tools")).data.tools,
  execute: async (toolName: string, parameters: Record<string, unknown>) => (await api.post<{ result: Record<string, unknown>; status: string; timestamp: string }>("/mcp/", { tool_name: toolName, parameters })).data,
};

export const healthApi = { readiness: async () => (await rootApi.get<ReadinessStatus>("/health/ready")).data };
