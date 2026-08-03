<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { Beaker, CircleGauge, Database, Plus, Play, RefreshCw, X } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import StatCard from "../components/StatCard.vue";
import EmptyState from "../components/EmptyState.vue";
import { evaluationApi, type EvalDashboard, type EvalDataset, type EvalRecord } from "../api";
import { getErrorMessage } from "../api/client";
import { useAuthStore } from "../stores/auth";
import { formatPercent } from "../lib/format";

const { t } = useI18n();
const auth = useAuthStore();
const dashboard = ref<EvalDashboard | null>(null);
const datasets = ref<EvalDataset[]>([]);
const history = ref<EvalRecord[]>([]);
const loading = ref(true);
const running = ref(false);
const modalOpen = ref(false);
const question = ref("");
const truth = ref("");
const saving = ref(false);
const notice = ref<{ tone: "success" | "error"; text: string } | null>(null);
const metrics = computed(() => dashboard.value ? [
  [t("evaluation.recall"), dashboard.value.recall_at_5], [t("evaluation.mrr"), dashboard.value.mrr],
  [t("evaluation.precision"), dashboard.value.context_precision], [t("evaluation.relevancy"), dashboard.value.answer_relevancy],
  [t("evaluation.completeness"), dashboard.value.completeness],
] as [string, number][] : []);

function notify(tone: "success" | "error", text: string): void { notice.value = { tone, text }; window.setTimeout(() => { notice.value = null; }, 4500); }
async function load(): Promise<void> {
  loading.value = true;
  const results = await Promise.allSettled([evaluationApi.dashboard(), evaluationApi.datasets(), evaluationApi.history()]);
  if (results[0].status === "fulfilled") dashboard.value = results[0].value;
  if (results[1].status === "fulfilled") datasets.value = results[1].value;
  if (results[2].status === "fulfilled") history.value = results[2].value;
  const rejected = results.find((result) => result.status === "rejected"); if (rejected?.status === "rejected") notify("error", getErrorMessage(rejected.reason, t("common.failed")));
  loading.value = false;
}
async function createDataset(): Promise<void> {
  if (!question.value.trim() || !truth.value.trim()) return; saving.value = true;
  try { await evaluationApi.createDataset(question.value.trim(), truth.value.trim()); modalOpen.value = false; question.value = ""; truth.value = ""; notify("success", t("evaluation.createSuccess")); await load(); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { saving.value = false; }
}
async function run(): Promise<void> {
  running.value = true;
  try { const result = await evaluationApi.run(); notify("success", t("evaluation.runSuccess", { count: result.total })); await load(); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { running.value = false; }
}
onMounted(load);
</script>

<template>
  <div>
    <PageHeader :title="t('evaluation.title')" :subtitle="t('evaluation.subtitle')">
      <template #actions><button class="button button-secondary" @click="load"><RefreshCw :size="15" />{{ t("common.refresh") }}</button><button v-if="auth.can('evaluation:run')" class="button button-secondary" @click="modalOpen = true"><Plus :size="15" />{{ t("evaluation.add") }}</button><button v-if="auth.can('evaluation:run')" class="button button-primary" :disabled="running || !datasets.length" @click="run"><span v-if="running" class="spinner" /><Play v-else :size="15" />{{ running ? t("evaluation.running") : t("evaluation.run") }}</button></template>
    </PageHeader>
    <div v-if="notice" class="inline-alert" :class="notice.tone === 'success' ? 'alert-success' : 'alert-error'">{{ notice.text }}</div>
    <div class="grid stats-grid eval-stats">
      <StatCard :label="t('evaluation.total')" :value="dashboard?.total_evaluations ?? 0" :icon="Database" tone="blue" />
      <StatCard :label="t('evaluation.faithfulness')" :value="dashboard ? formatPercent(dashboard.faithfulness) : '—'" :icon="CircleGauge" tone="teal" />
      <StatCard :label="t('evaluation.relevancy')" :value="dashboard ? formatPercent(dashboard.answer_relevancy) : '—'" :icon="Beaker" tone="violet" />
    </div>
    <div class="grid two-column">
      <section class="card">
        <div class="card-header"><h2>{{ t("evaluation.dataset") }}</h2><span class="dataset-count">{{ datasets.length }}</span></div>
        <div v-if="loading" class="loading-state"><span class="spinner" /></div>
        <div v-else-if="datasets.length" class="dataset-list"><article v-for="(item, index) in datasets" :key="item.id"><span>{{ String(index + 1).padStart(2, '0') }}</span><div><strong>{{ item.question }}</strong><p>{{ item.ground_truth }}</p></div></article></div>
        <EmptyState v-else :title="t('evaluation.noDataset')" />
      </section>
      <section class="card">
        <div class="card-header"><h2>{{ t("dashboard.quality") }}</h2></div>
        <div class="card-body">
          <div v-for="metric in metrics" :key="metric[0]" class="metric-row"><label>{{ metric[0] }}</label><div class="metric-bar"><span :style="{ width: `${Math.max(0, Math.min(100, metric[1] * 100))}%` }" /></div><strong>{{ formatPercent(metric[1]) }}</strong></div>
          <EmptyState v-if="!metrics.length" :title="t('evaluation.noHistory')" />
        </div>
      </section>
    </div>
    <section class="card history-card">
      <div class="card-header"><h2>{{ t("evaluation.history") }}</h2></div>
      <div v-if="history.length" class="table-wrap"><table class="data-table"><thead><tr><th>ID</th><th>{{ t("evaluation.recall") }}</th><th>{{ t("evaluation.mrr") }}</th><th>{{ t("evaluation.faithfulness") }}</th><th>{{ t("evaluation.precision") }}</th><th>{{ t("evaluation.relevancy") }}</th><th>{{ t("evaluation.completeness") }}</th></tr></thead><tbody><tr v-for="record in history" :key="record.id"><td class="mono">{{ record.id.slice(0, 8) }}</td><td>{{ formatPercent(record.recall_at_k) }}</td><td>{{ formatPercent(record.mrr) }}</td><td>{{ formatPercent(record.faithfulness) }}</td><td>{{ formatPercent(record.context_precision) }}</td><td>{{ formatPercent(record.answer_relevancy) }}</td><td>{{ formatPercent(record.completeness) }}</td></tr></tbody></table></div>
      <EmptyState v-else :title="t('evaluation.noHistory')" />
    </section>
    <div v-if="modalOpen" class="modal-backdrop" @click.self="modalOpen = false"><section class="modal"><header class="modal-header"><h2>{{ t("evaluation.add") }}</h2><button class="icon-button" @click="modalOpen = false"><X :size="18" /></button></header><div class="modal-body"><div class="form-field"><label>{{ t("evaluation.question") }}</label><textarea v-model="question" class="textarea" :placeholder="t('evaluation.questionPlaceholder')" /></div><div class="form-field"><label>{{ t("evaluation.truth") }}</label><textarea v-model="truth" class="textarea" :placeholder="t('evaluation.truthPlaceholder')" /></div></div><footer class="modal-footer"><button class="button button-secondary" @click="modalOpen = false">{{ t("common.cancel") }}</button><button class="button button-primary" :disabled="saving || !question.trim() || !truth.trim()" @click="createDataset"><Plus :size="15" />{{ t("common.create") }}</button></footer></section></div>
  </div>
</template>

<style scoped>
.eval-stats { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.dataset-count { min-width: 25px; padding: 4px 7px; color: var(--teal-700); text-align: center; background: var(--teal-50); border-radius: 5px; font-size: 10px; font-weight: 700; }
.dataset-list { max-height: 480px; overflow-y: auto; }
.dataset-list article { display: flex; align-items: flex-start; gap: 12px; padding: 15px 20px; border-bottom: 1px solid #edf3f5; }
.dataset-list article > span { color: #86a2af; font: 10px "Cascadia Code", Consolas, monospace; }
.dataset-list article div { min-width: 0; }
.dataset-list strong { color: var(--ink); font-size: 11px; line-height: 1.5; }
.dataset-list p { display: -webkit-box; margin: 5px 0 0; overflow: hidden; color: var(--muted); font-size: 10px; line-height: 1.5; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.history-card { margin-top: 16px; }
@media (max-width: 680px) { .eval-stats { grid-template-columns: 1fr; } }
</style>
