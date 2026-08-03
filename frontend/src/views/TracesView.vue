<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { useRoute, useRouter } from "vue-router";
import { Activity, Clock3, Cpu, RefreshCw, Route, Timer } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import EmptyState from "../components/EmptyState.vue";
import { ragApi, type TraceStep, type TraceSummary } from "../api";
import { getErrorMessage } from "../api/client";

const { t } = useI18n();
const route = useRoute(); const router = useRouter();
const traces = ref<TraceSummary[]>([]); const selected = ref<TraceSummary | null>(null); const loading = ref(true); const error = ref("");
const selectedId = computed(() => selected.value?.trace_id ?? selected.value?.id ?? "");
function traceId(trace: TraceSummary): string { return trace.trace_id ?? trace.id ?? ""; }
function timestamp(value?: string | number): string { if (!value) return "—"; const date = new Date(typeof value === "number" ? value * 1000 : value); return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString(document.documentElement.lang); }
function label(step: TraceStep): string { return step.name ?? step.node ?? "step"; }
async function choose(trace: TraceSummary): Promise<void> { const id = traceId(trace); if (!id) return; try { selected.value = await ragApi.trace(id); await router.replace({ query: { trace: id } }); } catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); } }
async function load(): Promise<void> { loading.value = true; error.value = ""; try { traces.value = await ragApi.traces(); const requested = typeof route.query.trace === "string" ? route.query.trace : ""; const target = traces.value.find((item) => traceId(item) === requested) ?? traces.value[0]; if (target) await choose(target); } catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); } finally { loading.value = false; } }
onMounted(load);
</script>

<template>
  <div>
    <PageHeader :title="t('traces.title')" :subtitle="t('traces.subtitle')"><template #actions><button class="button button-secondary" @click="load"><RefreshCw :size="15" />{{ t("common.refresh") }}</button></template></PageHeader>
    <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
    <div class="grid traces-layout">
      <section class="card trace-list-card"><div class="card-header"><h2>{{ t("traces.title") }}</h2><strong>{{ traces.length }}</strong></div><div v-if="loading" class="loading-state"><span class="spinner" /></div><div v-else-if="traces.length" class="trace-list"><button v-for="trace in traces" :key="traceId(trace)" :class="{ active: selectedId === traceId(trace) }" @click="choose(trace)"><span class="trace-icon"><Activity :size="15" /></span><div><strong>{{ trace.question ?? trace.query ?? traceId(trace) }}</strong><small>{{ timestamp(trace.started_at ?? trace.created_at ?? trace.timestamp) }} · {{ Math.round(trace.total_latency_ms ?? 0) }} ms</small></div></button></div><EmptyState v-else :title="t('traces.empty')" /></section>
      <section class="card trace-detail"><template v-if="selected"><div class="trace-summary"><div><span class="eyebrow">TRACE</span><h2>{{ selected.question ?? selected.query }}</h2><p class="mono">{{ selectedId }}</p></div><div class="trace-meta"><span><Timer :size="14" />{{ Math.round(selected.total_latency_ms ?? 0) }} ms</span><span><Cpu :size="14" />{{ selected.engine ?? "RAG" }}</span><span><Route :size="14" />{{ selected.steps?.length ?? 0 }} {{ t("traces.steps") }}</span></div></div><div class="timeline"><article v-for="(step, index) in selected.steps" :key="`${label(step)}-${index}`"><div class="timeline-rail"><span>{{ index + 1 }}</span><i /></div><div class="step-card"><header><strong>{{ label(step) }}</strong><span><Clock3 :size="12" />{{ Math.round(step.latency_ms ?? 0) }} ms</span></header><div v-if="step.error" class="inline-alert alert-error">{{ step.error }}</div><details v-if="step.input !== undefined"><summary>{{ t("traces.input") }}</summary><pre>{{ JSON.stringify(step.input, null, 2) }}</pre></details><details v-if="step.output !== undefined"><summary>{{ t("traces.output") }}</summary><pre>{{ JSON.stringify(step.output, null, 2) }}</pre></details></div></article></div></template><EmptyState v-else :title="t('traces.select')"><template #icon><Route :size="24" /></template></EmptyState></section>
    </div>
  </div>
</template>

<style scoped>
.traces-layout { grid-template-columns: 320px minmax(0,1fr); align-items: start; }.trace-list-card { position: sticky; top: 86px; }.trace-list-card .card-header > strong { color: var(--teal-700); font-size: 11px; }.trace-list { max-height: calc(100vh - 220px); overflow-y: auto; padding: 7px; }.trace-list button { width: 100%; display: flex; align-items: flex-start; gap: 9px; padding: 10px; text-align: left; background: transparent; border: 0; border-radius: 8px; cursor: pointer; }.trace-list button:hover { background: #f7fbfb; }.trace-list button.active { background: #edf9f7; }.trace-icon { width: 28px; height: 28px; flex: 0 0 28px; display: grid; place-items: center; color: var(--teal-700); background: white; border: 1px solid var(--line); border-radius: 7px; }.trace-list button > div { min-width: 0; }.trace-list strong, .trace-list small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }.trace-list strong { color: var(--ink); font-size: 10px; }.trace-list small { margin-top: 5px; color: var(--subtle); font-size: 9px; }
.trace-summary { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; padding: 21px; border-bottom: 1px solid var(--line); }.trace-summary h2 { max-width: 680px; margin: 7px 0; color: var(--ink); font-size: 16px; line-height: 1.45; }.trace-summary p { margin: 0; color: var(--subtle); }.trace-meta { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 7px; }.trace-meta span { display: inline-flex; align-items: center; gap: 5px; padding: 6px 8px; color: var(--muted); background: var(--surface-soft); border: 1px solid var(--line); border-radius: 6px; font-size: 9px; white-space: nowrap; }.timeline { padding: 22px; }.timeline article { display: grid; grid-template-columns: 30px minmax(0,1fr); }.timeline-rail { display: flex; align-items: center; flex-direction: column; }.timeline-rail span { width: 24px; height: 24px; display: grid; place-items: center; color: white; background: linear-gradient(145deg, var(--teal-600), #197ca7); border-radius: 7px; font-size: 9px; font-weight: 700; }.timeline-rail i { width: 1px; flex: 1; min-height: 22px; background: #cfe3e7; }.timeline article:last-child .timeline-rail i { display: none; }.step-card { min-width: 0; margin: 0 0 13px 9px; padding: 13px; background: #fafcfc; border: 1px solid var(--line); border-radius: 9px; }.step-card header { display: flex; align-items: center; justify-content: space-between; gap: 10px; }.step-card header strong { color: var(--ink); font: 11px "Cascadia Code", Consolas, monospace; }.step-card header span { display: flex; align-items: center; gap: 4px; color: var(--muted); font-size: 9px; }.step-card details { margin-top: 9px; }.step-card summary { color: var(--teal-700); cursor: pointer; font-size: 9px; font-weight: 700; }.step-card pre { max-height: 270px; overflow: auto; margin: 7px 0 0; padding: 10px; color: #d6ebf0; background: var(--navy-950); border-radius: 6px; font: 9px/1.55 "Cascadia Code", Consolas, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
@media (max-width: 980px) { .traces-layout { grid-template-columns: 1fr; }.trace-list-card { position: static; }.trace-list { max-height: 250px; } }
@media (max-width: 600px) { .trace-summary { flex-direction: column; }.trace-meta { justify-content: flex-start; } }
</style>

