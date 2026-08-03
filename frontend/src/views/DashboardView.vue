<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import { Activity, ArrowRight, CircleGauge, FilePlus2, Files, MessageSquareText, SearchCode, Send } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import StatCard from "../components/StatCard.vue";
import StatusBadge from "../components/StatusBadge.vue";
import EmptyState from "../components/EmptyState.vue";
import { chatApi, documentApi, evaluationApi, gapApi, healthApi, type ChatSession, type DocumentItem, type EvalDashboard, type GapStats } from "../api";
import { formatDate, formatPercent } from "../lib/format";
import { useAuthStore } from "../stores/auth";

const { t } = useI18n();
const router = useRouter();
const auth = useAuthStore();
const loading = ref(true);
const documents = ref<DocumentItem[]>([]);
const sessions = ref<ChatSession[]>([]);
const gaps = ref<GapStats>({});
const quality = ref<EvalDashboard | null>(null);
const healthy = ref(false);

const openGaps = computed(() => Number(gaps.value.open ?? gaps.value.unresolved ?? 0));
const metrics = computed(() => quality.value ? [
  { label: t("evaluation.recall"), value: quality.value.recall_at_5 },
  { label: t("evaluation.mrr"), value: quality.value.mrr },
  { label: t("evaluation.precision"), value: quality.value.context_precision },
  { label: t("evaluation.relevancy"), value: quality.value.answer_relevancy },
] : []);

async function load(): Promise<void> {
  loading.value = true;
  const tasks: Promise<void>[] = [];
  if (auth.can("observability:read")) tasks.push(healthApi.readiness().then((result) => { healthy.value = result.status.toLowerCase() === "ok"; }));
  if (auth.can("document:read")) tasks.push(documentApi.list().then((value) => { documents.value = value; }));
  if (auth.can("chat:use")) tasks.push(chatApi.sessions().then((value) => { sessions.value = value; }));
  if (auth.can("gap:read")) tasks.push(gapApi.stats().then((value) => { gaps.value = value; }));
  if (auth.can("evaluation:read")) tasks.push(evaluationApi.dashboard().then((value) => { quality.value = value; }));
  await Promise.allSettled(tasks);
  loading.value = false;
}

onMounted(load);
</script>

<template>
  <div class="dashboard-page">
    <section class="dashboard-hero">
      <div class="hero-copy">
        <span class="hero-kicker"><span />{{ t("dashboard.workspace") }}</span>
        <h1>{{ t("dashboard.heroTitle", { name: auth.user?.username || "" }) }}</h1>
        <p>{{ t("dashboard.heroSubtitle") }}</p>
        <div class="hero-actions">
          <button v-if="auth.can('chat:use')" class="button hero-primary" @click="router.push('/chat')"><Send :size="17" />{{ t("dashboard.ask") }}<ArrowRight :size="16" /></button>
          <button v-if="auth.can('document:write')" class="button hero-secondary" @click="router.push('/documents')"><FilePlus2 :size="17" />{{ t("dashboard.upload") }}</button>
        </div>
      </div>
      <div class="hero-visual" aria-hidden="true">
        <span class="orbit orbit-one" /><span class="orbit orbit-two" />
        <span class="knowledge-node node-main"><MessageSquareText :size="28" /></span>
        <span class="knowledge-node node-doc"><Files :size="19" /></span>
        <span class="knowledge-node node-quality"><CircleGauge :size="19" /></span>
      </div>
    </section>

    <div class="dashboard-section-head"><div><span>{{ t("dashboard.overview") }}</span><h2>{{ t("dashboard.today") }}</h2></div><p>{{ t("dashboard.accessHint") }}</p></div>
    <div class="grid dashboard-stats">
      <StatCard v-if="auth.can('document:read')" :label="t('dashboard.documents')" :value="loading ? '—' : documents.length" :hint="documents[0]?.title" :icon="Files" tone="blue" />
      <StatCard v-if="auth.can('chat:use')" :label="t('dashboard.sessions')" :value="loading ? '—' : sessions.length" :hint="sessions[0]?.title" :icon="MessageSquareText" tone="teal" />
      <StatCard v-if="auth.can('gap:read')" :label="t('dashboard.gaps')" :value="loading ? '—' : openGaps" :hint="`${gaps.total ?? 0} ${t('gaps.total')}`" :icon="SearchCode" tone="amber" />
      <StatCard v-if="auth.can('evaluation:read')" :label="t('dashboard.faithfulness')" :value="quality ? formatPercent(quality.faithfulness) : '—'" :hint="t('dashboard.records', { count: quality?.total_evaluations ?? 0 })" :icon="CircleGauge" tone="violet" />
    </div>

    <div class="grid dashboard-content">
      <section v-if="auth.can('evaluation:read')" class="card">
        <div class="card-header"><h2>{{ t("dashboard.quality") }}</h2><span class="status-badge status-success"><i />{{ quality?.total_evaluations ?? 0 }}</span></div>
        <div class="card-body">
          <template v-if="metrics.length">
            <div v-for="metric in metrics" :key="metric.label" class="metric-row">
              <label>{{ metric.label }}</label><div class="metric-bar"><span :style="{ width: `${Math.max(0, Math.min(100, metric.value * 100))}%` }" /></div><strong>{{ formatPercent(metric.value) }}</strong>
            </div>
          </template>
          <EmptyState v-else :title="t('evaluation.noHistory')" />
        </div>
      </section>
      <section v-if="auth.can('observability:read')" class="card">
        <div class="card-header"><h2>{{ t("dashboard.system") }}</h2><StatusBadge :status="healthy ? 'READY' : 'FAILED'" /></div>
        <div class="card-body service-list">
          <div class="service-row"><span class="service-label"><span class="health-dot" /><Activity :size="15" />{{ t("dashboard.knowledgeService") }}</span><strong>{{ healthy ? t("common.online") : t("common.offline") }}</strong></div>
          <button v-if="auth.can('observability:read')" class="button button-secondary button-sm" @click="router.push('/system-status')">{{ t("dashboard.viewSystemStatus") }}<ArrowRight :size="14" /></button>
        </div>
      </section>
      <section v-if="auth.can('document:read')" class="card">
        <div class="card-header"><h2>{{ t("dashboard.recentDocs") }}</h2><button class="button button-ghost button-sm" @click="router.push('/documents')">{{ t("common.view") }}<ArrowRight :size="14" /></button></div>
        <div v-if="documents.length" class="list-items">
          <div v-for="doc in documents.slice(0, 5)" :key="doc.id" class="list-item"><span class="list-item-icon"><Files :size="17" /></span><div class="list-item-main"><strong>{{ doc.title }}</strong><small>{{ formatDate(doc.created_at) }} · {{ doc.filename }}</small></div><StatusBadge :status="doc.status" /></div>
        </div>
        <EmptyState v-else :title="t('dashboard.noDocs')" />
      </section>
      <section v-if="auth.can('chat:use')" class="card">
        <div class="card-header"><h2>{{ t("dashboard.recentChats") }}</h2><button class="button button-ghost button-sm" @click="router.push('/chat')">{{ t("common.view") }}<ArrowRight :size="14" /></button></div>
        <div v-if="sessions.length" class="list-items">
          <button v-for="session in sessions.slice(0, 5)" :key="session.id" class="list-item list-button" @click="router.push({ path: '/chat', query: { session: session.id } })"><span class="list-item-icon"><MessageSquareText :size="17" /></span><div class="list-item-main"><strong>{{ session.title }}</strong><small>{{ formatDate(session.updated_at || session.created_at) }}</small></div><ArrowRight :size="15" /></button>
        </div>
        <EmptyState v-else :title="t('dashboard.noChats')" />
      </section>
    </div>
  </div>
</template>

<style scoped>
.dashboard-page { padding-top: 2px; }
.dashboard-hero { position: relative; min-height: 310px; overflow: hidden; display: flex; align-items: center; justify-content: space-between; gap: 40px; padding: clamp(34px,5vw,58px); color: white; background: linear-gradient(125deg, #082f49 0%, #075d6b 55%, #0b8b7d 100%); border: 1px solid rgba(255,255,255,.16); border-radius: 26px; box-shadow: 0 28px 70px rgba(7,57,75,.20); }
.dashboard-hero::before { content: ""; position: absolute; inset: 0; opacity: .13; background-image: linear-gradient(rgba(255,255,255,.25) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.25) 1px, transparent 1px); background-size: 42px 42px; mask-image: linear-gradient(90deg, transparent, #000 70%); }
.hero-copy { position: relative; z-index: 2; max-width: 680px; }.hero-kicker { display: flex; align-items: center; gap: 8px; color: #8bf0df; font-size: 11px; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }.hero-kicker > span { width: 7px; height: 7px; background: #5eead4; border-radius: 50%; box-shadow: 0 0 0 5px rgba(94,234,212,.13); }.hero-copy h1 { margin: 17px 0 12px; font-size: clamp(31px,4vw,48px); line-height: 1.1; letter-spacing: -.045em; }.hero-copy > p { max-width: 620px; margin: 0; color: #c0dfe3; font-size: 14px; line-height: 1.8; }.hero-actions { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 28px; }.hero-actions .button { min-height: 45px; padding: 0 18px; }.hero-primary { color: #073b4b; background: #effffc; border: 1px solid white; box-shadow: 0 12px 28px rgba(2,35,50,.2); }.hero-primary:hover { transform: translateY(-1px); background: white; }.hero-secondary { color: #e9fffb; background: rgba(255,255,255,.08); border-color: rgba(255,255,255,.22); }.hero-secondary:hover { background: rgba(255,255,255,.15); }
.hero-visual { position: relative; z-index: 1; width: 260px; height: 220px; flex: 0 0 260px; }.orbit { position: absolute; inset: 50%; border: 1px solid rgba(255,255,255,.2); border-radius: 50%; transform: translate(-50%,-50%); }.orbit-one { width: 190px; height: 190px; }.orbit-two { width: 270px; height: 270px; opacity: .55; }.knowledge-node { position: absolute; display: grid; place-items: center; color: white; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); border-radius: 18px; box-shadow: 0 16px 36px rgba(1,38,51,.2); backdrop-filter: blur(8px); }.node-main { width: 78px; height: 78px; left: 91px; top: 70px; background: linear-gradient(145deg, rgba(45,212,191,.75), rgba(25,126,164,.78)); }.node-doc { width: 52px; height: 52px; left: 7px; top: 24px; }.node-quality { width: 52px; height: 52px; right: 0; bottom: 18px; }
.dashboard-section-head { display: flex; align-items: end; justify-content: space-between; gap: 24px; margin: 34px 2px 16px; }.dashboard-section-head span { color: var(--teal-700); font-size: 10px; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }.dashboard-section-head h2 { margin: 6px 0 0; color: var(--ink); font-size: 21px; }.dashboard-section-head p { margin: 0; color: var(--muted); font-size: 12px; }
.dashboard-stats { grid-template-columns: repeat(auto-fit,minmax(220px,1fr)); margin-bottom: 18px; }.dashboard-content { grid-template-columns: repeat(2,minmax(0,1fr)); }
.list-button { width: 100%; text-align: left; background: transparent; border: 0; cursor: pointer; }
.list-button:hover { background: #fbfdfd; }
@media (max-width: 900px) { .hero-visual { display: none; }.dashboard-content { grid-template-columns: 1fr; } }
@media (max-width: 600px) { .dashboard-hero { min-height: auto; padding: 28px 24px; border-radius: 20px; }.dashboard-section-head { align-items: flex-start; flex-direction: column; gap: 7px; }.dashboard-stats { grid-template-columns: 1fr; } }
</style>
