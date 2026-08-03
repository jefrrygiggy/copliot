<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import { Archive, ArrowUpRight, CircleDotDashed, Gauge, RefreshCw, SearchCode, Sparkles, Workflow } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import StatCard from "../components/StatCard.vue";
import StatusBadge from "../components/StatusBadge.vue";
import EmptyState from "../components/EmptyState.vue";
import { gapApi, type Gap, type GapStats } from "../api";
import { getErrorMessage } from "../api/client";
import { useAuthStore } from "../stores/auth";

const { t } = useI18n();
const router = useRouter();
const auth = useAuthStore();
const gaps = ref<Gap[]>([]);
const priorities = ref<Gap[]>([]);
const stats = ref<GapStats>({});
const filter = ref("");
const loading = ref(true);
const error = ref("");

const visible = computed(() => filter.value ? gaps.value.filter((gap) => gap.status.toUpperCase() === filter.value) : gaps.value);
const archivedCount = computed(() => Number(stats.value.archived ?? 0));

function percent(value: number | null | undefined): string { return `${Math.round(Number(value ?? 0) * 100)}%`; }
function score(value: number | null | undefined): string { return Number(value ?? 0).toFixed(2); }
function typeLabel(type: string): string {
  const key = `gaps.types.${type}`;
  const translated = t(key);
  return translated === key ? type : translated;
}
function isClosed(gap: Gap): boolean { return ["ARCHIVED", "RESOLVED"].includes(gap.status.toUpperCase()); }

async function load(): Promise<void> {
  loading.value = true; error.value = "";
  try {
    [gaps.value, priorities.value, stats.value] = await Promise.all([
      gapApi.list(), gapApi.top(5), gapApi.stats(),
    ]);
  } catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); }
  finally { loading.value = false; }
}

function openWorkflow(gap: Gap): void {
  void router.push(`/gaps/${gap.id}`);
}

onMounted(load);
</script>

<template>
  <div>
    <PageHeader :title="t('gaps.title')" :subtitle="t('gaps.subtitle')">
      <template #actions><button class="button button-secondary" @click="load"><RefreshCw :size="15" />{{ t("common.refresh") }}</button></template>
    </PageHeader>

    <div class="grid stats-grid three-stats">
      <StatCard :label="t('gaps.unresolved')" :value="stats.open ?? 0" :icon="CircleDotDashed" tone="amber" />
      <StatCard :label="t('gaps.avgPriority')" :value="score(stats.avg_priority_score)" :icon="Gauge" tone="blue" />
      <StatCard :label="t('gaps.archived')" :value="archivedCount" :icon="Archive" tone="teal" />
    </div>

    <div v-if="error" class="inline-alert alert-error">{{ error }}</div>

    <section v-if="priorities.length" class="priority-board">
      <header><span><Sparkles :size="15" />{{ t("gaps.priorityQueue") }}</span><small>{{ t("gaps.priorityFormula") }}</small></header>
      <div class="priority-items">
        <article v-for="(gap, index) in priorities" :key="gap.id">
          <span class="priority-rank">{{ index + 1 }}</span>
          <div><strong>{{ gap.question }}</strong><small>{{ typeLabel(gap.gap_type) }} · {{ t("gaps.failureRate") }} {{ percent(gap.failure_rate) }}</small></div>
          <b>{{ score(gap.priority_score) }}</b>
          <button v-if="auth.can('gap:write')" class="icon-button" :title="t('gaps.govern')" @click="openWorkflow(gap)"><ArrowUpRight :size="16" /></button>
        </article>
      </div>
    </section>

    <div class="toolbar"><span /><select v-model="filter" class="select status-filter"><option value="">{{ t("common.all") }}</option><option value="OPEN">OPEN</option><option value="IN_PROGRESS">IN_PROGRESS</option><option value="WAITING_FOR_INDEX">WAITING_FOR_INDEX</option><option value="REEVALUATION_QUEUED">REEVALUATION_QUEUED</option><option value="REEVALUATING">REEVALUATING</option><option value="REEVALUATION_FAILED">REEVALUATION_FAILED</option><option value="ARCHIVED">ARCHIVED</option></select></div>
    <section class="card">
      <div v-if="loading" class="loading-state"><span class="spinner" /></div>
      <div v-else-if="visible.length" class="table-wrap"><table class="data-table">
        <thead><tr><th>{{ t("gaps.question") }}</th><th>{{ t("gaps.priority") }}</th><th>{{ t("gaps.failureRate") }}</th><th>{{ t("gaps.category") }}</th><th>{{ t("common.status") }}</th><th>{{ t("common.actions") }}</th></tr></thead>
        <tbody><tr v-for="gap in visible" :key="gap.id">
          <td class="primary-cell"><strong>{{ gap.question }}</strong><small>{{ typeLabel(gap.gap_type) }} · {{ gap.question_count }} {{ t("gaps.questions") }}</small></td>
          <td><strong class="score-value">{{ score(gap.priority_score) }}</strong><small class="weight-label">× {{ gap.business_weight }}</small></td>
          <td><span class="rate-value">{{ percent(gap.failure_rate) }}</span><small>{{ gap.failure_count }}/{{ gap.question_count }}</small></td>
          <td><span class="category-chip">{{ gap.category }}</span></td>
          <td><StatusBadge :status="gap.status" /><small v-if="gap.latest_score !== null" class="latest-score">{{ t("gaps.latest") }} {{ percent(gap.latest_score) }}</small></td>
          <td><button v-if="auth.can('gap:write') && !isClosed(gap)" class="button button-primary button-sm" @click="openWorkflow(gap)"><Workflow :size="13" />{{ t("gaps.govern") }}</button><span v-else>—</span></td>
        </tr></tbody>
      </table></div>
      <EmptyState v-else :title="t('gaps.empty')"><template #icon><SearchCode :size="24" /></template></EmptyState>
    </section>
  </div>
</template>

<style scoped>
.three-stats { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.status-filter { width: auto; min-width: 190px; }
.priority-board { margin-bottom: 18px; overflow: hidden; background: linear-gradient(115deg, #083a53, #075e62); border: 1px solid rgba(255,255,255,.08); border-radius: 15px; box-shadow: var(--shadow-md); }
.priority-board > header { display: flex; align-items: center; justify-content: space-between; padding: 14px 18px; color: #d8fbf6; border-bottom: 1px solid rgba(255,255,255,.1); }
.priority-board > header span { display: flex; align-items: center; gap: 7px; font-size: 11px; font-weight: 800; }.priority-board > header small { color: #a9d8d7; font-size: 9px; }
.priority-items { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); }.priority-items article { min-width: 0; display: grid; grid-template-columns: 26px minmax(0,1fr) auto 30px; align-items: center; gap: 9px; padding: 15px 17px; border-right: 1px solid rgba(255,255,255,.09); }.priority-items article:nth-child(3n) { border-right: 0; }
.priority-rank { width: 24px; height: 24px; display: grid; place-items: center; color: #083a53; background: #ccfbf1; border-radius: 7px; font-size: 10px; font-weight: 900; }.priority-items article div { min-width: 0; }.priority-items strong,.priority-items small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }.priority-items strong { color: white; font-size: 10px; }.priority-items small { margin-top: 5px; color: #a9d8d7; font-size: 8px; }.priority-items b { color: #f6d776; font: 700 13px "Cascadia Code", monospace; }.priority-items .icon-button { color: white; }
.score-value { display: inline-block; color: var(--teal-700); font: 700 13px "Cascadia Code", monospace; }.weight-label,.rate-value + small,.latest-score { display: block; margin-top: 4px; color: var(--subtle); font-size: 8px; }.rate-value { color: #176b9e; font-weight: 800; }.category-chip { display: inline-block; max-width: 150px; overflow: hidden; padding: 5px 7px; color: #176b9e; background: #eef8fd; border-radius: 6px; font: 9px "Cascadia Code", monospace; text-overflow: ellipsis; white-space: nowrap; }
@media (max-width: 900px) { .priority-items { grid-template-columns: 1fr; }.priority-items article { border-right: 0; border-bottom: 1px solid rgba(255,255,255,.09); } }
@media (max-width: 680px) { .three-stats { grid-template-columns: 1fr; }.priority-board > header { align-items: flex-start; flex-direction: column; gap: 5px; } }
</style>
