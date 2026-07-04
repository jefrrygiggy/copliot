import client from "./client";

export interface EvalDataset {
  id: string;
  question: string;
  ground_truth: string;
  expected_documents: Record<string, unknown>[];
}

export interface EvalRecord {
  id: string;
  dataset_id: string;
  recall_at_k?: number;
  mrr?: number;
  faithfulness?: number;
  context_precision?: number;
  answer_relevancy?: number;
  completeness?: number;
}

export interface EvalMetrics {
  avg_faithfulness: number;
  avg_relevance: number;
  avg_context_precision: number;
  avg_context_recall: number;
  total_records: number;
}

export interface ExperimentDoc {
  id: string;
  score: number;
  content: string;
}

export interface ExperimentStrategy {
  name: string;
  latency_ms: number;
  hit_count: number;
  top_score: number;
  docs: ExperimentDoc[];
}

export interface ExperimentResult {
  question: string;
  strategies: ExperimentStrategy[];
}

export const evaluationApi = {
  listDatasets: () =>
    client.get<EvalDataset[]>("/evaluation/datasets"),

  createDataset: (data: { name: string; description?: string }) =>
    client.post<EvalDataset>("/evaluation/datasets", data),

  getRecords: (datasetId: string) =>
    client.get<EvalRecord[]>(`/evaluation/datasets/${datasetId}/records`),

  runEvaluation: (datasetId: string) =>
    client.post(`/evaluation/datasets/${datasetId}/run`),

  getMetrics: (datasetId: string) =>
    client.get<EvalMetrics>(`/evaluation/datasets/${datasetId}/metrics`),

  getDashboardMetrics: () =>
    client.get<EvalMetrics>("/evaluation/metrics"),

  runExperiment: (question: string, top_k = 20) =>
    client.post<ExperimentResult>("/evaluation/experiment", { question, top_k }),
};
