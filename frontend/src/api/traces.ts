import client from "./client";

export interface TraceStep {
  name: string;
  input: Record<string, unknown>;
  output: Record<string, unknown>;
  started_at: number;
  ended_at: number | null;
  latency_ms: number;
  error: string | null;
}

export interface Trace {
  trace_id: string;
  user_id: string;
  session_id: string;
  question: string;
  engine: string;
  started_at: number;
  ended_at: number | null;
  total_latency_ms: number;
  steps: TraceStep[];
}

export const tracesApi = {
  list: (sessionId?: string, limit = 50) =>
    client.get<{ traces: Trace[] }>("/rag/traces", {
      params: { session_id: sessionId, limit },
    }),
  get: (traceId: string) =>
    client.get<{ trace: Trace }>(`/rag/traces/${traceId}`),
};
