<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { Activity, Clock3, Cpu, Database, RefreshCw, ServerCog } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import StatCard from "../components/StatCard.vue";
import StatusBadge from "../components/StatusBadge.vue";
import { healthApi, ragApi, type RAGStats, type ReadinessStatus } from "../api";
import { getErrorMessage } from "../api/client";

const { t } = useI18n();
const readiness = ref<ReadinessStatus | null>(null);
const ragStats = ref<RAGStats | null>(null);
const loading = ref(true);
const error = ref("");

const components = computed(() => Object.entries(readiness.value?.components ?? {}));
const healthyCount = computed(() => components.value.filter(([, item]) => item.status.toLowerCase() === "ok").length);
const overallHealthy = computed(() => readiness.value?.status.toLowerCase() === "ok");

function componentName(name: string): string {
  const known = ["mysql", "redis", "milvus", "rabbitmq"];
  return known.includes(name) ? t(`systemStatus.components.${name}`) : name;
}

async function load(): Promise<void> {
  loading.value = true; error.value = "";
  const results = await Promise.allSettled([healthApi.readiness(), ragApi.stats()]);
  if (results[0].status === "fulfilled") readiness.value = results[0].value;
  if (results[1].status === "fulfilled") ragStats.value = results[1].value;
  const failure = results.find((result) => result.status === "rejected");
  if (failure?.status === "rejected") error.value = getErrorMessage(failure.reason, t("systemStatus.refreshError"));
  loading.value = false;
}

onMounted(load);
</script>

<template>
  <div>
    <PageHeader :title="t('systemStatus.title')" :subtitle="t('systemStatus.subtitle')">
      <template #actions><button class="button button-secondary" :disabled="loading" @click="load"><RefreshCw :size="15" />{{ t("common.refresh") }}</button></template>
    </PageHeader>
    <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
    <div class="grid stats-grid status-stats">
      <StatCard :label="t('systemStatus.overall')" :value="loading ? '—' : (overallHealthy ? t('common.online') : t('common.offline'))" :icon="ServerCog" tone="teal" />
      <StatCard :label="t('systemStatus.healthyComponents')" :value="loading ? '—' : `${healthyCount} / ${components.length}`" :icon="Database" tone="blue" />
      <StatCard :label="t('dashboard.totalQueries')" :value="ragStats?.queries.total ?? 0" :icon="Activity" tone="violet" />
      <StatCard :label="t('dashboard.avgLatency')" :value="`${Math.round(ragStats?.queries.avg_latency_ms ?? 0)} ms`" :icon="Clock3" tone="amber" />
    </div>

    <div class="grid status-layout">
      <section class="card">
        <div class="card-header"><h2>{{ t("systemStatus.dependencies") }}</h2><StatusBadge :status="overallHealthy ? 'READY' : 'FAILED'" /></div>
        <div v-if="loading" class="loading-state"><span class="spinner" /></div>
        <div v-else class="dependency-list">
          <div v-for="component in components" :key="component[0]">
            <span class="dependency-icon"><Cpu :size="17" /></span>
            <div><strong>{{ componentName(component[0]) }}</strong><small v-if="component[1].error">{{ component[1].error }}</small></div>
            <span class="latency">{{ component[1].latency_ms?.toFixed(1) ?? "—" }} ms</span>
            <StatusBadge :status="component[1].status.toLowerCase() === 'ok' ? 'READY' : 'FAILED'" />
          </div>
        </div>
      </section>

      <section class="card">
        <div class="card-header"><h2>{{ t("systemStatus.tokenUsage") }}</h2></div>
        <div class="token-list">
          <div><span>{{ t("systemStatus.promptTokens") }}</span><strong>{{ ragStats?.tokens.prompt ?? 0 }}</strong></div>
          <div><span>{{ t("systemStatus.completionTokens") }}</span><strong>{{ ragStats?.tokens.completion ?? 0 }}</strong></div>
          <div class="token-total"><span>{{ t("systemStatus.totalTokens") }}</span><strong>{{ ragStats?.tokens.total ?? 0 }}</strong></div>
        </div>
      </section>
    </div>
  </div>
</template>

<style scoped>
.status-stats { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.status-layout { grid-template-columns: minmax(0, 1.4fr) minmax(280px, .6fr); align-items: start; }
.dependency-list > div { display: grid; grid-template-columns: 36px minmax(0, 1fr) auto auto; align-items: center; gap: 11px; padding: 13px 18px; border-bottom: 1px solid #edf3f5; }
.dependency-list > div:last-child { border-bottom: 0; }
.dependency-icon { width: 34px; height: 34px; display: grid; place-items: center; color: var(--teal-700); background: var(--teal-50); border-radius: 8px; }
.dependency-list strong, .dependency-list small { display: block; }
.dependency-list strong { color: var(--ink); font-size: 12px; }
.dependency-list small { margin-top: 4px; color: var(--danger); font-size: 10px; }
.latency { color: var(--muted); font: 11px "Cascadia Code", Consolas, monospace; }
.token-list > div { display: flex; align-items: center; justify-content: space-between; padding: 16px 19px; border-bottom: 1px solid #edf3f5; }
.token-list > div:last-child { border-bottom: 0; }
.token-list span { color: var(--muted); font-size: 12px; }
.token-list strong { color: var(--ink); font: 15px "Cascadia Code", Consolas, monospace; }
.token-list .token-total { background: var(--teal-50); }
.token-total strong { color: var(--teal-700); }
@media (max-width: 960px) { .status-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }.status-layout { grid-template-columns: 1fr; } }
@media (max-width: 560px) { .status-stats { grid-template-columns: 1fr; }.dependency-list > div { grid-template-columns: 36px minmax(0, 1fr) auto; }.latency { grid-column: 2; }.dependency-list .status-badge { grid-column: 3; grid-row: 1 / span 2; } }
</style>
