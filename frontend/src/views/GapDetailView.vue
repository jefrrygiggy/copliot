<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { useRoute, useRouter } from "vue-router";
import {
  ArrowLeft,
  CheckCircle2,
  FileUp,
  History,
  RefreshCw,
  Sparkles,
  TriangleAlert,
} from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import StatusBadge from "../components/StatusBadge.vue";
import {
  documentApi,
  gapApi,
  type DocumentItem,
  type DocumentVisibility,
  type GapDetail,
} from "../api";
import { getErrorMessage } from "../api/client";
import { formatDate } from "../lib/format";
import { useAuthStore } from "../stores/auth";

const { t } = useI18n();
const route = useRoute();
const router = useRouter();
const auth = useAuthStore();
const gapId = String(route.params.id || "");
const detail = ref<GapDetail | null>(null);
const documents = ref<DocumentItem[]>([]);
const loading = ref(true);
const submitting = ref(false);
const error = ref("");
const notice = ref("");
const documentId = ref("");
const uploadFile = ref<File | null>(null);
const uploadTitle = ref("");
const uploadVisibility = ref<DocumentVisibility>(
  auth.user?.department_id ? "department" : "public",
);
const groundTruth = ref("");
const businessWeight = ref(1);
const category = ref("general");
const targetScore = ref(0.75);
const minImprovement = ref(0.05);
let pollTimer: number | undefined;

const gap = computed(() => detail.value?.gap ?? null);
const occurrences = computed(() => detail.value?.occurrences ?? []);
const evaluationRecords = computed(() => detail.value?.evaluation_records ?? []);
const activeStatus = computed(() =>
  ["WAITING_FOR_INDEX", "REEVALUATION_QUEUED", "REEVALUATING"].includes(
    gap.value?.status || "",
  ),
);
const canSubmit = computed(
  () =>
    auth.can("gap:write") &&
    Boolean((documentId.value || uploadFile.value) && groundTruth.value.trim()),
);
const metrics = [
  "composite",
  "recall_at_k",
  "mrr",
  "faithfulness",
  "context_precision",
  "answer_relevancy",
  "completeness",
] as const;

function percent(value: number | null | undefined): string {
  return value == null ? "—" : `${Math.round(value * 100)}%`;
}

function chooseFile(event: Event): void {
  const input = event.target as HTMLInputElement;
  uploadFile.value = input.files?.[0] ?? null;
  if (uploadFile.value) documentId.value = "";
}

function applyGapDefaults(): void {
  if (!gap.value) return;
  documentId.value = gap.value.remediation_document_id || "";
  groundTruth.value = gap.value.remediation_ground_truth || "";
  businessWeight.value = gap.value.business_weight;
  category.value = gap.value.category || "general";
  targetScore.value = gap.value.target_score;
  minImprovement.value = gap.value.min_improvement;
}

async function load(initial = false): Promise<void> {
  if (initial) loading.value = true;
  error.value = "";
  try {
    const [nextDetail, nextDocuments] = await Promise.all([
      gapApi.detail(gapId),
      documentApi.list(100),
    ]);
    const previousStatus = detail.value?.gap.status;
    detail.value = nextDetail;
    documents.value = nextDocuments.filter(
      (item) => !["DELETED", "FAILED"].includes(item.status.toUpperCase()),
    );
    if (initial) applyGapDefaults();
    if (previousStatus && previousStatus !== nextDetail.gap.status) {
      notice.value = t("gaps.statusChanged", { status: nextDetail.gap.status });
    }
    schedulePoll();
  } catch (cause) {
    error.value = getErrorMessage(cause, t("common.failed"));
  } finally {
    loading.value = false;
  }
}

function schedulePoll(): void {
  if (pollTimer) window.clearTimeout(pollTimer);
  if (activeStatus.value) {
    pollTimer = window.setTimeout(() => void load(false), 4000);
  }
}

async function submitRemediation(): Promise<void> {
  if (!canSubmit.value || !gap.value) return;
  submitting.value = true;
  error.value = "";
  notice.value = "";
  try {
    let selectedDocumentId = documentId.value;
    if (uploadFile.value) {
      const uploaded = await documentApi.upload(
        uploadFile.value,
        uploadTitle.value.trim() || undefined,
        uploadVisibility.value,
        uploadVisibility.value === "department" && auth.user?.department_id
          ? [auth.user.department_id]
          : [],
      );
      selectedDocumentId = uploaded.document_id;
    }
    await gapApi.triage(gapId, {
      business_weight: Number(businessWeight.value),
      category: category.value.trim() || "general",
      target_score: Number(targetScore.value),
      min_improvement: Number(minImprovement.value),
    });
    const plan = await gapApi.prepareRemediation(gapId, {
      document_id: selectedDocumentId,
      ground_truth: groundTruth.value.trim(),
    });
    notice.value = plan.queued
      ? t("gaps.regressionQueued")
      : t("gaps.waitingForIndex");
    uploadFile.value = null;
    await load(false);
  } catch (cause) {
    error.value = getErrorMessage(cause, t("gaps.workflowFailed"));
  } finally {
    submitting.value = false;
  }
}

onMounted(() => void load(true));
onBeforeUnmount(() => {
  if (pollTimer) window.clearTimeout(pollTimer);
});
</script>

<template>
  <div>
    <PageHeader
      :title="t('gaps.detailTitle')"
      :subtitle="gap?.question || t('gaps.detailSubtitle')"
    >
      <template #actions>
        <button class="button button-secondary" @click="router.push('/gaps')">
          <ArrowLeft :size="15" />{{ t("gaps.backToList") }}
        </button>
        <button class="button button-secondary" @click="load(false)">
          <RefreshCw :size="15" />{{ t("common.refresh") }}
        </button>
      </template>
    </PageHeader>

    <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
    <div v-if="notice" class="inline-alert alert-success">{{ notice }}</div>
    <div v-if="loading" class="loading-state"><span class="spinner" /></div>

    <template v-else-if="gap">
      <section class="card gap-summary">
        <div>
          <small>{{ t("gaps.originalQuestion") }}</small>
          <h2>{{ gap.question }}</h2>
          <p>
            {{ t("gaps.failureSamples", { count: gap.failure_count }) }} ·
            {{ t("gaps.priority") }} {{ gap.priority_score.toFixed(2) }}
          </p>
        </div>
        <StatusBadge :status="gap.status" />
      </section>

      <section class="flow-strip">
        <div class="done"><CheckCircle2 :size="17" /><span>{{ t("gaps.flow.feedback") }}</span></div>
        <div :class="{ done: Boolean(gap.remediation_document_id) }"><FileUp :size="17" /><span>{{ t("gaps.flow.repair") }}</span></div>
        <div :class="{ done: ['REEVALUATION_QUEUED', 'REEVALUATING', 'ARCHIVED'].includes(gap.status) }"><RefreshCw :size="17" /><span>{{ t("gaps.flow.regression") }}</span></div>
        <div :class="{ done: gap.status === 'ARCHIVED' }"><Sparkles :size="17" /><span>{{ t("gaps.flow.archive") }}</span></div>
      </section>

      <div class="detail-grid">
        <section class="card remediation-card">
          <header>
            <div><h3>{{ t("gaps.repairTitle") }}</h3><p>{{ t("gaps.repairHint") }}</p></div>
            <TriangleAlert v-if="gap.last_evaluation_error" :size="19" />
          </header>
          <div v-if="gap.last_evaluation_error" class="inline-alert alert-error">{{ gap.last_evaluation_error }}</div>

          <div class="form-grid">
            <label>{{ t("gaps.category") }}<input v-model="category" class="input" /></label>
            <label>{{ t("gaps.businessWeight") }}<input v-model.number="businessWeight" class="input" type="number" min="0.1" max="10" step="0.1" /></label>
            <label>{{ t("gaps.targetScore") }}<input v-model.number="targetScore" class="input" type="number" min="0" max="1" step="0.05" /></label>
            <label>{{ t("gaps.minImprovement") }}<input v-model.number="minImprovement" class="input" type="number" min="0" max="1" step="0.05" /></label>
          </div>

          <label>{{ t("gaps.existingDocument") }}
            <select v-model="documentId" class="select" @change="uploadFile = null">
              <option value="">{{ t("gaps.selectDocument") }}</option>
              <option v-for="doc in documents" :key="doc.id" :value="doc.id">{{ doc.title }} · {{ doc.status }}</option>
            </select>
          </label>
          <div class="or-divider">{{ t("gaps.orUpload") }}</div>
          <label class="upload-box">
            <FileUp :size="21" />
            <span>{{ uploadFile?.name || t("gaps.chooseRepairFile") }}</span>
            <input type="file" hidden @change="chooseFile" />
          </label>
          <input v-if="uploadFile" v-model="uploadTitle" class="input" :placeholder="t('documents.titlePlaceholder')" />
          <label v-if="uploadFile">{{ t("documents.visibility") }}
            <select v-model="uploadVisibility" class="select">
              <option value="public">{{ t("documents.visibilityPublic") }}</option>
              <option v-if="auth.user?.department_id" value="department">{{ t("documents.visibilityDepartment") }}</option>
            </select>
          </label>
          <label>{{ t("gaps.groundTruth") }}
            <textarea v-model="groundTruth" class="textarea" rows="5" :placeholder="t('gaps.groundTruthHint')" />
          </label>
          <button class="button button-primary submit-button" :disabled="!canSubmit || submitting" @click="submitRemediation">
            <span v-if="submitting" class="spinner" />{{ submitting ? t("gaps.capturingBaseline") : t("gaps.startRepair") }}
          </button>
        </section>

        <section class="card metrics-card">
          <header><div><h3>{{ t("gaps.beforeAfter") }}</h3><p>{{ t("gaps.beforeAfterHint") }}</p></div></header>
          <table>
            <thead><tr><th>{{ t("gaps.metric") }}</th><th>{{ t("gaps.before") }}</th><th>{{ t("gaps.after") }}</th></tr></thead>
            <tbody>
              <tr v-for="metric in metrics" :key="metric">
                <td>{{ t(`gaps.metrics.${metric}`) }}</td>
                <td>{{ percent(gap.baseline_metrics?.[metric]) }}</td>
                <td :class="{ improved: Number(gap.latest_metrics?.[metric] ?? 0) > Number(gap.baseline_metrics?.[metric] ?? 0) }">{{ percent(gap.latest_metrics?.[metric]) }}</td>
              </tr>
            </tbody>
          </table>
          <p v-if="gap.resolution_notes" class="resolution-notes">{{ gap.resolution_notes }}</p>
        </section>
      </div>

      <div class="detail-grid">
        <section class="card history-card">
          <header><History :size="18" /><h3>{{ t("gaps.feedbackEvidence") }}</h3></header>
          <article v-for="item in occurrences" :key="item.id">
            <div><strong>{{ t(`chat.feedbackReasons.${item.reason || 'answer_not_relevant'}`) }}</strong><small>{{ formatDate(item.created_at) }}</small></div>
            <p>{{ item.question }}</p>
            <blockquote v-if="item.answer_snapshot">{{ item.answer_snapshot }}</blockquote>
          </article>
          <p v-if="!occurrences.length" class="empty-copy">{{ t("gaps.noEvidence") }}</p>
        </section>

        <section class="card history-card">
          <header><RefreshCw :size="18" /><h3>{{ t("gaps.regressionHistory") }}</h3></header>
          <article v-for="record in evaluationRecords" :key="record.id">
            <div><strong>{{ record.run_phase }}</strong><small>{{ formatDate(record.created_at) }}</small></div>
            <p>Recall {{ percent(record.recall_at_k) }} · {{ t("evaluation.faithfulness") }} {{ percent(record.faithfulness) }} · MRR {{ percent(record.mrr) }}</p>
          </article>
          <p v-if="!evaluationRecords.length" class="empty-copy">{{ t("gaps.noRegression") }}</p>
        </section>
      </div>
    </template>
  </div>
</template>

<style scoped>
.gap-summary { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; padding: 22px; }
.gap-summary small, .gap-summary p, .remediation-card header p, .metrics-card header p { color: var(--muted); font-size: 11px; }
.gap-summary h2 { margin: 7px 0; color: var(--ink); font-size: 18px; line-height: 1.5; }
.flow-strip { display: grid; grid-template-columns: repeat(4, 1fr); margin: 14px 0; padding: 15px 18px; background: white; border: 1px solid var(--line); border-radius: 10px; }
.flow-strip div { position: relative; display: flex; align-items: center; gap: 7px; color: var(--subtle); font-size: 10px; }
.flow-strip div:not(:last-child)::after { content: ""; position: absolute; right: 12px; width: 35%; height: 1px; background: var(--line); }
.flow-strip .done { color: var(--teal-700); font-weight: 700; }
.detail-grid { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(330px, .85fr); gap: 14px; margin-bottom: 14px; }
.remediation-card, .metrics-card, .history-card { padding: 20px; }
.remediation-card header, .metrics-card header, .history-card header { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; margin-bottom: 16px; }
h3 { margin: 0 0 4px; color: var(--ink); font-size: 13px; }
.form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
label { display: grid; gap: 6px; margin-bottom: 12px; color: var(--muted); font-size: 10px; font-weight: 700; }
.input, .select, .textarea { width: 100%; }
.textarea { padding: 10px 12px; color: var(--ink); border: 1px solid var(--line-strong); border-radius: 8px; resize: vertical; font: inherit; line-height: 1.6; }
.or-divider { margin: 2px 0 10px; color: var(--subtle); text-align: center; font-size: 9px; }
.upload-box { display: flex; align-items: center; justify-content: center; gap: 8px; min-height: 64px; color: var(--teal-700); border: 1px dashed #83c9c1; border-radius: 8px; cursor: pointer; }
.submit-button { width: 100%; justify-content: center; }
.metrics-card table { width: 100%; border-collapse: collapse; font-size: 10px; }
.metrics-card th, .metrics-card td { padding: 9px 6px; border-bottom: 1px solid var(--line); text-align: right; }
.metrics-card th:first-child, .metrics-card td:first-child { text-align: left; }
.metrics-card .improved { color: var(--teal-700); font-weight: 800; }
.resolution-notes { padding: 10px; color: var(--muted); background: #f7fafb; border-radius: 7px; font-size: 9px; line-height: 1.6; }
.history-card header { justify-content: flex-start; color: var(--teal-700); }
.history-card article { padding: 11px 0; border-top: 1px solid var(--line); }
.history-card article > div { display: flex; justify-content: space-between; gap: 8px; font-size: 10px; }
.history-card article p, .history-card blockquote { margin: 6px 0 0; color: var(--muted); font-size: 10px; line-height: 1.6; }
.history-card blockquote { padding: 7px 9px; background: #f7fafb; border-left: 2px solid var(--teal-500); }
.empty-copy { color: var(--subtle); font-size: 10px; }
@media (max-width: 900px) {
  .detail-grid { grid-template-columns: 1fr; }
  .flow-strip { grid-template-columns: 1fr 1fr; gap: 12px; }
  .flow-strip div::after { display: none; }
}
</style>
