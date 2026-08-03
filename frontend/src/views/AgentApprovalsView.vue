<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { Check, Clock3, RefreshCw, ShieldAlert, X } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import EmptyState from "../components/EmptyState.vue";
import { approvalApi, type AgentApproval } from "../api";
import { getErrorMessage } from "../api/client";
import { formatDate } from "../lib/format";

const { t } = useI18n();
const items = ref<AgentApproval[]>([]);
const loading = ref(true);
const deciding = ref("");
const error = ref("");
const filter = ref("pending");
const reason = ref<Record<string, string>>({});
const pendingCount = computed(() => items.value.filter((item) => item.status === "pending").length);

async function load(): Promise<void> {
  loading.value = true; error.value = "";
  try { items.value = await approvalApi.list(filter.value); }
  catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); }
  finally { loading.value = false; }
}

async function decide(item: AgentApproval, decision: "approve" | "reject"): Promise<void> {
  const note = reason.value[item.id]?.trim() || "";
  if (decision === "reject" && !note) { error.value = t("approvals.rejectionRequired"); return; }
  if (!window.confirm(t(decision === "approve" ? "approvals.approveConfirm" : "approvals.rejectConfirm"))) return;
  deciding.value = item.id; error.value = "";
  try {
    const updated = await approvalApi.decide(item.id, decision, note);
    const index = items.value.findIndex((entry) => entry.id === item.id);
    if (index >= 0) items.value[index] = updated;
    if (filter.value === "pending") items.value = items.value.filter((entry) => entry.status === "pending");
  } catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); }
  finally { deciding.value = ""; }
}

onMounted(load);
</script>

<template>
  <div>
    <PageHeader :title="t('approvals.title')" :subtitle="t('approvals.subtitle')">
      <template #actions><button class="button button-secondary" :disabled="loading" @click="load"><RefreshCw :size="15" />{{ t("common.refresh") }}</button></template>
    </PageHeader>
    <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
    <div class="approval-summary card"><span><ShieldAlert :size="19" /></span><div><strong>{{ pendingCount }}</strong><small>{{ t("approvals.pending") }}</small></div><select v-model="filter" class="select" @change="load"><option value="pending">{{ t("approvals.pending") }}</option><option value="">{{ t("approvals.all") }}</option><option value="completed">{{ t("approvals.completed") }}</option><option value="rejected">{{ t("approvals.rejected") }}</option><option value="failed">{{ t("approvals.failed") }}</option></select></div>
    <div v-if="loading" class="loading-state card"><span class="spinner" /></div>
    <EmptyState v-else-if="!items.length" :title="t('approvals.empty')" :description="t('approvals.emptyDesc')"><template #icon><Check :size="22" /></template></EmptyState>
    <div v-else class="approval-list">
      <article v-for="item in items" :key="item.id" class="approval-card card">
        <div class="approval-head"><span class="risk"><ShieldAlert :size="14" />HIGH</span><span class="status" :class="item.status"><Clock3 :size="13" />{{ t(`approvals.${item.status}`) }}</span><small>{{ formatDate(item.created_at) }}</small></div>
        <h3>{{ item.question }}</h3>
        <dl><div><dt>{{ t("approvals.tool") }}</dt><dd>{{ item.payload.tool_name || "—" }}</dd></div><div><dt>{{ t("approvals.requester") }}</dt><dd>{{ item.requester_id }}</dd></div><div><dt>{{ t("approvals.parameters") }}</dt><dd><code>{{ JSON.stringify(item.payload.parameters || {}, null, 2) }}</code></dd></div></dl>
        <div v-if="item.status === 'pending'" class="decision-row"><input v-model="reason[item.id]" :placeholder="t('approvals.reasonPlaceholder')" /><button class="button button-danger" :disabled="deciding === item.id" @click="decide(item, 'reject')"><X :size="14" />{{ t("approvals.reject") }}</button><button class="button button-primary" :disabled="deciding === item.id" @click="decide(item, 'approve')"><Check :size="14" />{{ t("approvals.approve") }}</button></div>
        <div v-if="item.result_answer" class="result-box">{{ item.result_answer }}</div>
      </article>
    </div>
  </div>
</template>

<style scoped>
.approval-summary{display:flex;align-items:center;gap:12px;padding:14px 16px;margin-bottom:14px}.approval-summary>span{width:38px;height:38px;display:grid;place-items:center;color:#b54708;background:#fff4e5;border-radius:9px}.approval-summary div{display:flex;flex-direction:column}.approval-summary strong{font-size:20px}.approval-summary small{color:var(--muted);font-size:10px}.approval-summary .select{margin-left:auto;width:150px}.approval-list{display:grid;gap:12px}.approval-card{padding:18px}.approval-head{display:flex;align-items:center;gap:8px}.approval-head small{margin-left:auto;color:var(--subtle);font-size:9px}.risk,.status{display:inline-flex;align-items:center;gap:4px;padding:4px 7px;border-radius:5px;font-size:9px}.risk{color:#b42318;background:#fef3f2}.status{color:#475467;background:#f2f4f7}.status.completed{color:#067647;background:#ecfdf3}.status.failed,.status.rejected{color:#b42318;background:#fef3f2}.approval-card h3{margin:14px 0;color:var(--ink);font-size:14px}.approval-card dl{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:0}.approval-card dl>div:last-child{grid-column:1/-1}.approval-card dt{color:var(--subtle);font-size:9px}.approval-card dd{margin:4px 0 0;color:#344054;font-size:11px}.approval-card code{display:block;max-height:150px;overflow:auto;padding:9px;background:#f7fafb;border-radius:7px;white-space:pre-wrap}.decision-row{display:flex;gap:8px;margin-top:14px;padding-top:14px;border-top:1px solid var(--line)}.decision-row input{min-width:0;flex:1;padding:8px 10px;border:1px solid var(--line-strong);border-radius:7px}.button-danger{color:#b42318;background:#fff;border:1px solid #fda29b}.result-box{margin-top:12px;padding:10px;color:#175cd3;background:#eff8ff;border-radius:7px;font-size:11px;white-space:pre-wrap}@media(max-width:700px){.approval-card dl{grid-template-columns:1fr}.decision-row{flex-wrap:wrap}.decision-row input{flex-basis:100%}}
</style>
