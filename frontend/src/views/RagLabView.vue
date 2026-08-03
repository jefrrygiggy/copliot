<script setup lang="ts">
import { computed, ref } from "vue";
import { BookOpenText, FlaskConical, Route, Search, Sparkles } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import EmptyState from "../components/EmptyState.vue";
import { ragApi, type RAGResponse } from "../api";
import { getErrorMessage } from "../api/client";
import { formatPercent } from "../lib/format";

const { t } = useI18n();
const question = ref("");
const strategy = ref("");
const result = ref<RAGResponse | null>(null);
const loading = ref(false);
const error = ref("");
const strategies = ["", "fast_faq", "standard", "procedural", "deep_research", "low_latency", "high_accuracy"];
const sourceTitle = (source: Record<string, unknown>, index: number) => String(source.title ?? source.document_title ?? source.filename ?? `Source ${index + 1}`);
const sourceContent = (source: Record<string, unknown>) => String(source.content ?? source.text ?? source.chunk_text ?? source.snippet ?? "");
const sourceScore = (source: Record<string, unknown>) => Number(source.score ?? source.rerank_score ?? source.similarity ?? 0);
const meta = computed(() => result.value ? [
  [t("rag.faithfulness"), formatPercent(result.value.faithfulness)], [t("rag.intent"), result.value.intent || "—"],
  [t("rag.engine"), result.value.engine || "—"], [t("rag.traceId"), result.value.trace_id || "—"],
] : []);
async function run(): Promise<void> {
  if (!question.value.trim()) return; loading.value = true; error.value = ""; result.value = null;
  try { result.value = await ragApi.query(crypto.randomUUID(), question.value.trim(), strategy.value || undefined); }
  catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); }
  finally { loading.value = false; }
}
</script>

<template>
  <div>
    <PageHeader :title="t('rag.title')" :subtitle="t('rag.subtitle')" />
    <section class="rag-query-card card">
      <div class="query-form">
        <div class="form-field strategy-field"><label>{{ t("rag.strategy") }}</label><select v-model="strategy" class="select"><option v-for="item in strategies" :key="item || 'default'" :value="item">{{ t(`rag.strategies.${item || 'default'}`) }}</option></select></div>
        <div class="form-field question-field"><label>{{ t("rag.question") }}</label><div class="query-input"><Search :size="18" /><input v-model="question" class="input" :placeholder="t('rag.placeholder')" @keyup.enter="run" /></div></div>
        <button class="button button-primary run-button" :disabled="loading || !question.trim()" @click="run"><span v-if="loading" class="spinner" /><FlaskConical v-else :size="16" />{{ loading ? t("rag.running") : t("rag.run") }}</button>
      </div>
    </section>
    <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
    <div v-if="loading" class="rag-loading card"><span class="lab-pulse"><Sparkles :size="25" /></span><strong>{{ t("rag.running") }}</strong><div class="pipeline"><span>Intent</span><i /><span>Hybrid Search</span><i /><span>Rerank</span><i /><span>Generate</span><i /><span>Verify</span></div></div>
    <div v-else-if="result" class="grid rag-results">
      <section class="card answer-card"><div class="card-header"><h2>{{ t("rag.answer") }}</h2><span class="status-badge status-success"><i />{{ formatPercent(result.faithfulness) }}</span></div><div class="card-body answer-text">{{ result.answer }}</div></section>
      <section class="card meta-card"><div class="card-header"><h2>{{ t("rag.metadata") }}</h2></div><div class="meta-list"><div v-for="item in meta" :key="item[0]"><span>{{ item[0] }}</span><strong :class="{ mono: item[0] === t('rag.traceId') }">{{ item[1] }}</strong></div></div></section>
      <section class="card sources-card"><div class="card-header"><h2>{{ t("rag.sources") }}</h2><span>{{ result.sources.length }}</span></div><div v-if="result.sources.length" class="source-cards"><article v-for="(source, index) in result.sources" :key="index"><div class="source-number">{{ index + 1 }}</div><div><strong><BookOpenText :size="14" />{{ sourceTitle(source, index) }}</strong><p>{{ sourceContent(source) || JSON.stringify(source) }}</p></div><span v-if="sourceScore(source)" class="source-score">{{ sourceScore(source).toFixed(3) }}</span></article></div><EmptyState v-else :title="t('common.noData')" /></section>
    </div>
    <section v-else class="card"><EmptyState :title="t('rag.empty')"><template #icon><Route :size="24" /></template></EmptyState></section>
  </div>
</template>

<style scoped>
.rag-query-card { margin-bottom: 16px; padding: 18px; }
.query-form { display: grid; grid-template-columns: 190px minmax(260px, 1fr) auto; align-items: end; gap: 12px; }
.query-input { position: relative; }.query-input svg { position: absolute; left: 12px; top: 50%; z-index: 1; color: var(--subtle); transform: translateY(-50%); }.query-input .input { padding-left: 38px; }
.run-button { height: 40px; }
.rag-loading { min-height: 300px; display: flex; align-items: center; justify-content: center; flex-direction: column; gap: 14px; }
.lab-pulse { width: 56px; height: 56px; display: grid; place-items: center; color: var(--teal-700); background: var(--teal-50); border-radius: 16px; animation: breathe 1.4s ease-in-out infinite; }
@keyframes breathe { 50% { transform: scale(1.06); box-shadow: 0 0 0 10px rgba(20,184,166,.07); } }
.rag-loading strong { font-size: 12px; }.pipeline { display: flex; align-items: center; color: var(--muted); font: 9px "Cascadia Code", Consolas, monospace; }.pipeline i { width: 20px; height: 1px; margin: 0 6px; background: var(--line-strong); }
.rag-results { grid-template-columns: minmax(0, 1.6fr) minmax(260px, .6fr); }
.answer-text { color: #29475d; font-size: 13px; line-height: 1.85; white-space: pre-wrap; }.meta-list > div { display: flex; flex-direction: column; gap: 5px; padding: 13px 17px; border-bottom: 1px solid #edf3f5; }.meta-list > div:last-child { border: 0; }.meta-list span { color: var(--subtle); font-size: 9px; }.meta-list strong { color: var(--ink); font-size: 11px; overflow-wrap: anywhere; }
.sources-card { grid-column: 1 / -1; }.sources-card .card-header > span { color: var(--teal-700); font-size: 11px; font-weight: 700; }.source-cards { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 0; }.source-cards article { min-width: 0; display: grid; grid-template-columns: 27px minmax(0,1fr) auto; align-items: flex-start; gap: 10px; padding: 16px 18px; border-right: 1px solid #edf3f5; border-bottom: 1px solid #edf3f5; }.source-number { width: 25px; height: 25px; display: grid; place-items: center; color: var(--teal-700); background: var(--teal-50); border-radius: 6px; font-size: 9px; font-weight: 700; }.source-cards strong { display: flex; align-items: center; gap: 6px; color: var(--ink); font-size: 11px; }.source-cards p { display: -webkit-box; margin: 6px 0 0; overflow: hidden; color: var(--muted); font-size: 10px; line-height: 1.55; -webkit-line-clamp: 3; -webkit-box-orient: vertical; }.source-score { color: #176b9e; font: 9px "Cascadia Code", Consolas, monospace; }
@media (max-width: 900px) { .query-form { grid-template-columns: 1fr 1fr; }.question-field { grid-column: 1 / -1; grid-row: 1; }.run-button { grid-column: 2; }.rag-results { grid-template-columns: 1fr; }.sources-card { grid-column: auto; } }
@media (max-width: 620px) { .query-form { display: flex; align-items: stretch; flex-direction: column; }.pipeline { display: none; }.source-cards { grid-template-columns: 1fr; } }
</style>

