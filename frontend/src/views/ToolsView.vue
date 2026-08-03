<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { CheckCircle2, Code2, Play, PlugZap, RefreshCw, ShieldAlert, Wrench } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import EmptyState from "../components/EmptyState.vue";
import { mcpApi, type MCPStatus, type ToolDefinition } from "../api";
import { getErrorMessage } from "../api/client";
import { formatDate } from "../lib/format";

const { t } = useI18n();
const status = ref<MCPStatus | null>(null);
const tools = ref<ToolDefinition[]>([]);
const selected = ref<ToolDefinition | null>(null);
const parameters = ref("{}");
const result = ref<unknown>(null);
const loading = ref(true);
const running = ref(false);
const error = ref("");
const selectedName = computed(() => selected.value?.name ?? selected.value?.tool_name ?? "");
const risk = computed(() => String(selected.value?.risk_level ?? "low"));

async function load(): Promise<void> {
  loading.value = true; error.value = "";
  try { status.value = await mcpApi.status(); tools.value = status.value.tools?.length ? status.value.tools : await mcpApi.tools(); if (!selected.value && tools.value.length) selected.value = tools.value[0]; }
  catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); }
  finally { loading.value = false; }
}
async function execute(): Promise<void> {
  if (!selectedName.value) return; error.value = ""; result.value = null;
  let parsed: Record<string, unknown>;
  try { const value: unknown = JSON.parse(parameters.value || "{}"); if (!value || Array.isArray(value) || typeof value !== "object") throw new Error(); parsed = value as Record<string, unknown>; }
  catch { error.value = t("tools.invalidJson"); return; }
  running.value = true;
  try { result.value = await mcpApi.execute(selectedName.value, parsed); }
  catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); }
  finally { running.value = false; }
}
watch(selected, (value) => { parameters.value = "{}"; result.value = null; error.value = ""; if (value?.parameters && Object.keys(value.parameters).length === 0) parameters.value = "{}"; });
onMounted(load);
</script>

<template>
  <div>
    <PageHeader :title="t('tools.title')" :subtitle="t('tools.subtitle')"><template #actions><span class="connection-label" :class="status?.connected ? 'connected' : 'disconnected'"><span />{{ status?.connected ? t("tools.connected") : t("tools.disconnected") }}</span><button class="button button-secondary" @click="load"><RefreshCw :size="15" />{{ t("common.refresh") }}</button></template></PageHeader>
    <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
    <div class="grid tools-layout">
      <section class="card tool-catalog"><div class="card-header"><div><h2>{{ t("tools.available") }}</h2><p v-if="status?.last_ping">{{ t("tools.lastPing") }} · {{ formatDate(status.last_ping) }}</p></div><strong>{{ tools.length }}</strong></div>
        <div v-if="loading" class="loading-state"><span class="spinner" /></div>
        <div v-else-if="tools.length" class="tool-list"><button v-for="tool in tools" :key="tool.name ?? tool.tool_name" :class="{ active: selected === tool }" @click="selected = tool"><span><Wrench :size="16" /></span><div><strong>{{ tool.name ?? tool.tool_name }}</strong><p>{{ tool.description }}</p></div></button></div>
        <EmptyState v-else :title="t('tools.noTools')" />
      </section>
      <section class="card tool-runner">
        <template v-if="selected"><div class="runner-head"><div><span class="eyebrow">MCP TOOL</span><h2>{{ selectedName }}</h2><p>{{ selected.description }}</p></div><span class="risk-label"><ShieldAlert :size="13" />{{ risk }}</span></div>
          <div class="runner-grid"><div><div class="form-field"><label>{{ t("tools.parameters") }}</label><textarea v-model="parameters" class="textarea mono parameter-editor" spellcheck="false" :placeholder="t('tools.parametersHint')" /></div><div class="schema-panel"><strong><Code2 :size="14" />Schema</strong><pre>{{ JSON.stringify(selected.parameters ?? selected.input_schema ?? {}, null, 2) }}</pre></div><button class="button button-primary execute-button" :disabled="running" @click="execute"><span v-if="running" class="spinner" /><Play v-else :size="15" />{{ t("common.execute") }}</button></div>
            <div class="result-panel"><strong>{{ t("tools.result") }}</strong><pre v-if="result" class="json-block">{{ JSON.stringify(result, null, 2) }}</pre><EmptyState v-else :title="t('common.noData')"><template #icon><CheckCircle2 :size="22" /></template></EmptyState></div></div>
        </template>
        <EmptyState v-else :title="t('tools.choose')"><template #icon><PlugZap :size="24" /></template></EmptyState>
      </section>
    </div>
  </div>
</template>

<style scoped>
.connection-label { display: inline-flex; align-items: center; gap: 7px; font-size: 10px; font-weight: 700; }.connection-label > span { width: 7px; height: 7px; border-radius: 50%; }.connected { color: var(--success); }.connected > span { background: #10a977; box-shadow: 0 0 0 3px rgba(16,169,119,.12); }.disconnected { color: var(--danger); }.disconnected > span { background: var(--danger); }
.tools-layout { grid-template-columns: 280px minmax(0, 1fr); }.tool-catalog .card-header > strong { color: var(--teal-700); font-size: 12px; }.tool-list { max-height: 680px; overflow-y: auto; padding: 7px; }.tool-list button { width: 100%; display: flex; align-items: flex-start; gap: 10px; padding: 11px; text-align: left; background: transparent; border: 0; border-radius: 8px; cursor: pointer; }.tool-list button:hover { background: #f7fbfb; }.tool-list button.active { background: #edf9f7; box-shadow: inset 3px 0 0 var(--teal-500); }.tool-list button > span { width: 30px; height: 30px; flex: 0 0 30px; display: grid; place-items: center; color: var(--teal-700); background: white; border: 1px solid var(--line); border-radius: 7px; }.tool-list button div { min-width: 0; }.tool-list strong { display: block; overflow: hidden; color: var(--ink); font: 10px "Cascadia Code", Consolas, monospace; text-overflow: ellipsis; white-space: nowrap; }.tool-list p { display: -webkit-box; margin: 5px 0 0; overflow: hidden; color: var(--muted); font-size: 9px; line-height: 1.45; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.runner-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; padding: 20px; border-bottom: 1px solid var(--line); }.runner-head h2 { margin: 6px 0; color: var(--ink); font: 17px "Cascadia Code", Consolas, monospace; }.runner-head p { max-width: 660px; margin: 0; color: var(--muted); font-size: 10px; line-height: 1.55; }.risk-label { display: inline-flex; align-items: center; gap: 5px; padding: 5px 8px; color: #9a681d; background: #fff6e3; border-radius: 6px; font-size: 9px; font-weight: 700; }.runner-grid { display: grid; grid-template-columns: minmax(260px, .7fr) minmax(300px, 1fr); gap: 18px; padding: 20px; }.parameter-editor { min-height: 160px; }.schema-panel { margin-top: 13px; padding: 12px; background: #f7fafb; border: 1px solid var(--line); border-radius: 8px; }.schema-panel > strong, .result-panel > strong { display: flex; align-items: center; gap: 6px; color: var(--ink); font-size: 10px; }.schema-panel pre { max-height: 200px; overflow: auto; margin: 9px 0 0; color: #496678; font: 9px/1.6 "Cascadia Code", Consolas, monospace; white-space: pre-wrap; }.execute-button { width: 100%; margin-top: 13px; }.result-panel { min-width: 0; }.result-panel .json-block { margin-top: 9px; min-height: 330px; }.result-panel .empty-state { margin-top: 9px; min-height: 330px; background: var(--surface-soft); border-radius: 8px; }
@media (max-width: 1000px) { .tools-layout { grid-template-columns: 1fr; }.tool-list { max-height: 250px; }.runner-grid { grid-template-columns: 1fr; } }
</style>

