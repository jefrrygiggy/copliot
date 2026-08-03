<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from "vue";
import { useRoute, useRouter } from "vue-router";
import { Bot, Check, Clipboard, FileText, Menu, MessageSquarePlus, Send, ShieldQuestion, Sparkles, Square, ThumbsDown, ThumbsUp, Trash2, UserRound, X } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import EmptyState from "../components/EmptyState.vue";
import { approvalApi, chatApi, type ChatMessage, type ChatSession } from "../api";
import { getErrorMessage } from "../api/client";
import { streamChat, type StreamEvent } from "../lib/sse";
import { formatDate } from "../lib/format";
import { useAuthStore } from "../stores/auth";

interface UiMessage extends ChatMessage { pending?: boolean; cancelled?: boolean; approvalId?: string; approvalStatus?: string; sources?: Record<string, unknown>[]; traceId?: string | null; steps?: string[]; faithfulness?: number; degraded?: boolean }

const { t, tm } = useI18n();
const route = useRoute();
const router = useRouter();
const auth = useAuthStore();
const sessions = ref<ChatSession[]>([]);
const activeId = ref("");
const messages = ref<UiMessage[]>([]);
const input = ref("");
const loading = ref(true);
const sending = ref(false);
const error = ref("");
const historyOpen = ref(false);
const messageList = ref<HTMLElement | null>(null);
const suggestions = computed(() => tm("chat.suggestions") as string[]);
const strategies = ["", "fast_faq", "standard", "procedural", "deep_research", "low_latency", "high_accuracy"] as const;
const feedbackReasons = ["answer_not_relevant", "incorrect", "citation_error", "incomplete", "outdated"] as const;
const activeStrategy = ref<string>("");
const activeController = ref<AbortController | null>(null);
const activeAssistant = ref<UiMessage | null>(null);
const feedbackTarget = ref<UiMessage | null>(null);
const selectedFeedbackReason = ref<(typeof feedbackReasons)[number]>("answer_not_relevant");
const feedbackSubmitting = ref(false);
const pollingApprovals = new Set<string>();

function stopGeneration(): void {
  activeController.value?.abort();
  if (activeAssistant.value) {
    activeAssistant.value.pending = false;
    activeAssistant.value.cancelled = true;
  }
}

async function watchApproval(message: UiMessage, approvalId: string): Promise<void> {
  if (pollingApprovals.has(approvalId)) return;
  pollingApprovals.add(approvalId);
  try {
    for (let attempt = 0; attempt < 90 && pollingApprovals.has(approvalId); attempt += 1) {
      await new Promise((resolve) => window.setTimeout(resolve, attempt === 0 ? 0 : 2000));
      if (!pollingApprovals.has(approvalId)) break;
      const approval = await approvalApi.get(approvalId);
      message.approvalStatus = approval.status;
      if (["completed", "failed"].includes(approval.status)) {
        if (approval.result_answer && activeId.value === message.session_id) {
          const resultId = approval.result_message_id || `approval-result-${approval.id}`;
          if (!messages.value.some((item) => item.id === resultId)) {
            messages.value.push({ id: resultId, session_id: message.session_id, role: "assistant", content: approval.result_answer, token_count: 0, created_at: approval.updated_at || new Date().toISOString() });
            await scrollBottom();
          }
        }
        break;
      }
    }
  } catch (cause) { error.value = getErrorMessage(cause, t("chat.approvalPollError")); }
  finally { pollingApprovals.delete(approvalId); }
}

async function loadSessions(): Promise<void> {
  sessions.value = await chatApi.sessions();
  const fromQuery = typeof route.query.session === "string" ? route.query.session : "";
  const target = sessions.value.find((item) => item.id === fromQuery)?.id || sessions.value[0]?.id;
  if (target) await selectSession(target);
  loading.value = false;
}

async function selectSession(id: string): Promise<void> {
  if (sending.value) stopGeneration();
  const found = sessions.value.find((s) => s.id === id);
  activeId.value = id; historyOpen.value = false; error.value = "";
  activeStrategy.value = found?.strategy ?? "";
  await router.replace({ query: { session: id } });
  messages.value = await chatApi.messages(id);
  await scrollBottom();
}

async function changeStrategy(value: string): Promise<void> {
  const previous = activeStrategy.value;
  const next = value || null;
  if (!activeId.value) return;
  activeStrategy.value = value;
  try {
    const updated = await chatApi.updateSessionStrategy(activeId.value, next);
    const idx = sessions.value.findIndex((s) => s.id === updated.id);
    if (idx >= 0) sessions.value[idx] = { ...sessions.value[idx], ...updated };
  } catch (cause) {
    activeStrategy.value = previous;
    error.value = getErrorMessage(cause, t("common.failed"));
  }
}

async function createSession(stopActive = true): Promise<string> {
  if (stopActive && sending.value) stopGeneration();
  const created = await chatApi.createSession(t("chat.untitled"));
  sessions.value.unshift(created); activeId.value = created.id; messages.value = [];
  await router.replace({ query: { session: created.id } });
  return created.id;
}

async function deleteSession(session: ChatSession): Promise<void> {
  if (!window.confirm(t("chat.deleteConfirm", { name: session.title }))) return;
  if (activeId.value === session.id && sending.value) stopGeneration();
  try {
    await chatApi.deleteSession(session.id);
    sessions.value = sessions.value.filter((item) => item.id !== session.id);
    if (activeId.value === session.id) {
      activeId.value = "";
      messages.value = [];
      const next = sessions.value[0];
      if (next) await selectSession(next.id);
      else await router.replace({ query: {} });
    }
  } catch (cause) {
    error.value = getErrorMessage(cause, t("chat.deleteError"));
  }
}

function applyStreamEvent(message: UiMessage, event: StreamEvent): void {
  if (event.event === "token") message.content += String(event.data.content ?? "");
  else if (event.event === "replace") message.content = String(event.data.content ?? "");
  else if (["sources", "citations", "retrieval"].includes(event.event) && Array.isArray(event.data.sources)) message.sources = event.data.sources as Record<string, unknown>[];
  else if (event.event === "step") message.steps?.push(`${String(event.data.name ?? "step")}: ${String(event.data.status ?? "")}`);
  else if (event.event === "rag_degraded") message.degraded = true;
  else if (event.event === "approval_required") {
    message.approvalId = typeof event.data.approval_id === "string" ? event.data.approval_id : undefined;
    message.approvalStatus = String(event.data.status || "pending");
    if (!message.content) message.content = t("chat.approvalWaiting");
    if (message.approvalId) void watchApproval(message, message.approvalId);
  }
  else if (event.event === "done") {
    message.traceId = typeof event.data.trace_id === "string" ? event.data.trace_id : message.traceId;
    if (Array.isArray(event.data.sources)) message.sources = event.data.sources as Record<string, unknown>[];
    if (typeof event.data.faithfulness === "number") message.faithfulness = event.data.faithfulness;
  } else if (event.event === "message_saved") {
    if (typeof event.data.message_id === "string") message.id = event.data.message_id;
    if (typeof event.data.trace_id === "string") message.traceId = event.data.trace_id;
  }
  void scrollBottom();
}

async function send(value = input.value): Promise<void> {
  const text = value.trim(); if (!text || sending.value) return;
  error.value = ""; sending.value = true; input.value = "";
  const controller = new AbortController();
  activeController.value = controller;
  try {
    const sessionId = activeId.value || await createSession(false);
    messages.value.push({ id: `local-user-${Date.now()}`, session_id: sessionId, role: "user", content: text, token_count: 0, created_at: new Date().toISOString() });
    const assistant: UiMessage = { id: `local-ai-${Date.now()}`, session_id: sessionId, role: "assistant", content: "", token_count: 0, created_at: new Date().toISOString(), pending: true, sources: [], steps: [] };
    activeAssistant.value = assistant;
    messages.value.push(assistant); await scrollBottom();
    await streamChat(sessionId, text, (event) => applyStreamEvent(assistant, event), controller.signal);
    assistant.pending = false;
    sessions.value = await chatApi.sessions();
  } catch (cause) {
    if (controller.signal.aborted) {
      if (activeAssistant.value) { activeAssistant.value.pending = false; activeAssistant.value.cancelled = true; }
    } else {
      error.value = getErrorMessage(cause, t("chat.sendError"));
      messages.value = messages.value.filter((item) => !(item.pending && !item.content));
    }
  } finally {
    if (activeController.value === controller) activeController.value = null;
    activeAssistant.value = null;
    sending.value = false;
  }
}

function keydown(event: KeyboardEvent): void {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void send(); }
}

async function copy(content: string): Promise<void> { await navigator.clipboard.writeText(content); }
function openNegativeFeedback(message: UiMessage): void {
  if (message.pending || message.id.startsWith("local-")) return;
  feedbackTarget.value = message;
  selectedFeedbackReason.value = (message.feedback_reason as (typeof feedbackReasons)[number]) || "answer_not_relevant";
}
async function submitFeedback(message: UiMessage, sentiment: "positive" | "negative", reason?: string | null): Promise<void> {
  if (message.pending || message.id.startsWith("local-")) return;
  const previous = { feedback: message.feedback, reason: message.feedback_reason };
  message.feedback = sentiment;
  message.feedback_reason = sentiment === "negative" ? (reason || message.feedback_reason || "answer_not_relevant") : null;
  try { await chatApi.feedback(message.id, sentiment, message.feedback_reason); }
  catch (cause) { message.feedback = previous.feedback; message.feedback_reason = previous.reason; error.value = getErrorMessage(cause, t("chat.feedbackError")); }
}
async function confirmNegativeFeedback(): Promise<void> {
  if (!feedbackTarget.value) return;
  feedbackSubmitting.value = true;
  try {
    await submitFeedback(feedbackTarget.value, "negative", selectedFeedbackReason.value);
    feedbackTarget.value = null;
  } finally {
    feedbackSubmitting.value = false;
  }
}
async function scrollBottom(): Promise<void> { await nextTick(); messageList.value?.scrollTo({ top: messageList.value.scrollHeight, behavior: "smooth" }); }

onMounted(async () => { try { await loadSessions(); } catch (cause) { error.value = getErrorMessage(cause, t("common.failed")); loading.value = false; } });
onBeforeUnmount(() => { stopGeneration(); pollingApprovals.clear(); });
</script>

<template>
  <div class="chat-page">
    <PageHeader :title="t('chat.title')" :subtitle="t('chat.subtitle')">
      <template #actions>
        <select class="select" :value="activeStrategy" :disabled="!activeId" :title="t('rag.strategy')" @change="(e) => changeStrategy((e.target as HTMLSelectElement).value)">
          <option v-for="item in strategies" :key="item || 'default'" :value="item">{{ t(`rag.strategies.${item || 'default'}`) }}</option>
        </select>
        <button class="button button-primary" @click="createSession()"><MessageSquarePlus :size="16" />{{ t("chat.newChat") }}</button>
      </template>
    </PageHeader>
    <div class="chat-workspace card" :class="{ 'history-open': historyOpen }">
      <aside class="chat-history">
        <div class="chat-history-head"><strong>{{ t("chat.sessions") }}</strong><button class="icon-button chat-mobile-close" @click="historyOpen = false"><Check :size="17" /></button></div>
        <div v-if="loading" class="loading-state"><span class="spinner" /></div>
        <div v-else class="session-list">
          <div v-for="session in sessions" :key="session.id" class="session-row" :class="{ active: activeId === session.id }">
            <button class="session-select" @click="selectSession(session.id)">
              <MessageSquarePlus :size="15" /><span><strong>{{ session.title }}</strong><small>{{ formatDate(session.updated_at || session.created_at) }}</small></span>
            </button>
            <button class="session-delete" :title="t('common.delete')" :aria-label="t('common.delete')" @click="deleteSession(session)"><Trash2 :size="13" /></button>
          </div>
        </div>
      </aside>
      <section class="chat-main">
        <div class="chat-mobile-bar"><button class="button button-secondary button-sm" @click="historyOpen = true"><Menu :size="15" />{{ t("chat.sessions") }}</button></div>
        <div ref="messageList" class="message-list">
          <EmptyState v-if="!messages.length && !loading" :title="t('chat.emptyTitle')" :description="t('chat.emptyDesc')">
            <template #icon><Sparkles :size="23" /></template>
            <div class="suggestions"><button v-for="suggestion in suggestions" :key="suggestion" @click="send(suggestion)">{{ suggestion }}</button></div>
          </EmptyState>
          <article v-for="message in messages" :key="message.id" class="message" :class="message.role">
            <span class="message-avatar"><UserRound v-if="message.role === 'user'" :size="17" /><Bot v-else :size="18" /></span>
            <div class="message-content">
              <div class="message-meta"><strong>{{ message.role === "user" ? t("chat.you") : t("chat.assistant") }}</strong><small>{{ formatDate(message.created_at) }}</small></div>
              <div v-if="message.content" class="message-text">{{ message.content }}</div>
              <div v-if="message.pending && !message.content" class="thinking"><span class="spinner" />{{ t("chat.thinking") }}</div>
              <div v-if="message.cancelled" class="answer-banner banner-cancelled">{{ t("chat.cancelled") }}</div>
              <div v-if="message.approvalId" class="answer-banner banner-approval"><ShieldQuestion :size="14" />{{ t(`chat.approvalStatus.${message.approvalStatus || 'pending'}`) }}</div>
              <div v-if="message.degraded" class="answer-banner banner-degraded">{{ t("chat.degradedBanner") }}</div>
              <div v-else-if="message.role === 'assistant' && typeof message.faithfulness === 'number' && message.faithfulness < 0.8" class="answer-banner banner-low-confidence">{{ t("chat.lowConfidenceBanner", { score: Math.round((message.faithfulness ?? 0) * 100) + "%" }) }}</div>
              <div v-if="message.steps?.length && message.pending" class="step-trail"><span v-for="step in message.steps.slice(-3)" :key="step">{{ step }}</span></div>
              <div v-if="message.sources?.length" class="source-list"><strong>{{ t("chat.sources") }}</strong><div><span v-for="(source, index) in message.sources" :key="index"><FileText :size="12" />{{ String(source.title ?? source.filename ?? source.document_title ?? `#${index + 1}`) }}</span></div></div>
              <div v-if="message.role === 'assistant' && message.content" class="message-actions"><button @click="copy(message.content)"><Clipboard :size="13" />{{ t("common.copied") }}</button><button :class="{ active: message.feedback === 'positive' }" :title="t('chat.helpful')" @click="submitFeedback(message, 'positive')"><ThumbsUp :size="13" />{{ t("chat.helpful") }}</button><button :class="{ active: message.feedback === 'negative' }" :title="t('chat.notHelpful')" @click="openNegativeFeedback(message)"><ThumbsDown :size="13" />{{ t("chat.notHelpful") }}</button><button v-if="message.traceId && auth.can('observability:read')" @click="router.push({ path: '/traces', query: { trace: message.traceId } })">{{ t("chat.trace") }}</button></div>
            </div>
          </article>
        </div>
        <div class="composer-wrap">
          <div v-if="error" class="inline-alert alert-error">{{ error }}</div>
          <div class="composer"><textarea v-model="input" :placeholder="t('chat.placeholder')" rows="2" :disabled="sending" @keydown="keydown" /><button :disabled="!sending && !input.trim()" :title="sending ? t('chat.stop') : undefined" @click="sending ? stopGeneration() : send()"><Square v-if="sending" :size="16" fill="currentColor" /><Send v-else :size="18" /></button></div>
        </div>
      </section>
    </div>
    <div v-if="feedbackTarget" class="modal-backdrop" @click.self="feedbackTarget = null">
      <section class="modal feedback-modal">
        <header class="modal-header">
          <div><h2>{{ t("chat.feedbackTitle") }}</h2><small>{{ t("chat.feedbackHint") }}</small></div>
          <button class="icon-button" :disabled="feedbackSubmitting" @click="feedbackTarget = null"><X :size="18" /></button>
        </header>
        <div class="modal-body">
          <label v-for="reason in feedbackReasons" :key="reason" class="feedback-option">
            <input v-model="selectedFeedbackReason" type="radio" :value="reason" />
            <span>{{ t(`chat.feedbackReasons.${reason}`) }}</span>
          </label>
        </div>
        <footer class="modal-footer">
          <button class="button button-secondary" :disabled="feedbackSubmitting" @click="feedbackTarget = null">{{ t("common.cancel") }}</button>
          <button class="button button-primary" :disabled="feedbackSubmitting" @click="confirmNegativeFeedback">{{ t("chat.submitFeedback") }}</button>
        </footer>
      </section>
    </div>
  </div>
</template>

<style scoped>
.chat-workspace { height: calc(100vh - 270px); min-height: 0; display: grid; grid-template-columns: 245px minmax(0, 1fr); overflow: hidden; }
.chat-history { min-width: 0; background: #f7fafb; border-right: 1px solid var(--line); }
.chat-history-head { height: 54px; display: flex; align-items: center; justify-content: space-between; padding: 0 16px; border-bottom: 1px solid var(--line); font-size: 12px; }
.chat-mobile-close, .chat-mobile-bar { display: none; }
.session-list { height: calc(100% - 54px); overflow-y: auto; padding: 8px; }
.session-row { display: flex; align-items: center; border-radius: 8px; }
.session-row:hover, .session-row.active { background: white; }
.session-row.active { box-shadow: 0 1px 8px rgba(8,50,77,.07); }
.session-select { min-width: 0; flex: 1; display: flex; align-items: flex-start; gap: 9px; padding: 10px; color: var(--muted); text-align: left; background: transparent; border: 0; cursor: pointer; }
.session-row.active .session-select { color: var(--teal-700); }
.session-select > svg { margin-top: 2px; flex: 0 0 auto; }
.session-select span { min-width: 0; }
.session-delete { width: 28px; height: 28px; flex: 0 0 28px; display: grid; place-items: center; margin-right: 5px; color: transparent; background: transparent; border: 0; border-radius: 6px; cursor: pointer; }
.session-row:hover .session-delete, .session-delete:focus-visible { color: var(--subtle); }
.session-delete:hover { color: #b42318 !important; background: #fff1f0; }
.session-list strong, .session-list small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.session-list strong { color: var(--ink); font-size: 11px; }
.session-list small { margin-top: 4px; font-size: 9px; }
.chat-main { min-width: 0; min-height: 0; height: 100%; display: flex; flex-direction: column; }
.message-list { flex: 1 1 0; min-height: 0; overflow-y: auto; padding: 20px clamp(18px, 5vw, 72px); scroll-behavior: smooth; }
.message { display: flex; align-items: flex-start; gap: 12px; max-width: 850px; margin: 0 auto 24px; }
.message-avatar { width: 32px; height: 32px; flex: 0 0 32px; display: grid; place-items: center; border-radius: 9px; }
.message.user .message-avatar { color: #176b9e; background: #e4f3fb; }
.message.assistant .message-avatar { color: var(--teal-700); background: #dcf7f2; }
.message-content { min-width: 0; flex: 1; }
.message-meta { display: flex; align-items: center; gap: 9px; margin: 1px 0 7px; }
.message-meta strong { color: var(--ink); font-size: 11px; }
.message-meta small { color: var(--subtle); font-size: 9px; }
.message-text { color: #29475d; font-size: 13px; line-height: 1.82; white-space: pre-wrap; overflow-wrap: anywhere; }
.message.user .message-text { display: inline-block; padding: 10px 13px; background: #eff7fb; border-radius: 4px 11px 11px 11px; }
.thinking { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 11px; }
.step-trail { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.step-trail span { padding: 3px 6px; color: #2e718d; background: #edf8fc; border-radius: 5px; font: 9px "Cascadia Code", Consolas, monospace; }
.answer-banner { margin-top: 10px; padding: 7px 11px; border-radius: 6px; font-size: 11px; line-height: 1.5; }
.banner-degraded { color: #b54708; background: #fff7ed; border: 1px solid #fed7aa; }
.banner-low-confidence { color: #92400e; background: #fffbeb; border: 1px solid #fde68a; }
.banner-cancelled { color: #475467; background: #f2f4f7; border: 1px solid #d0d5dd; }
.banner-approval { display: flex; align-items: center; gap: 6px; color: #b54708; background: #fff7ed; border: 1px solid #fed7aa; }
.source-list { margin-top: 14px; padding: 10px 12px; background: #f6fbfb; border-left: 3px solid var(--teal-500); border-radius: 0 7px 7px 0; }
.source-list > strong { color: var(--teal-700); font-size: 10px; }
.source-list > div { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }
.source-list span { display: inline-flex; align-items: center; gap: 4px; padding: 4px 7px; color: #426374; background: white; border: 1px solid var(--line); border-radius: 5px; font-size: 9px; }
.message-actions { display: flex; gap: 10px; margin-top: 9px; }
.message-actions button { display: inline-flex; align-items: center; gap: 4px; padding: 0; color: var(--subtle); background: none; border: 0; cursor: pointer; font-size: 9px; }
.message-actions button:hover { color: var(--teal-700); }
.message-actions button.active { color: var(--teal-700); font-weight: 750; }
.feedback-modal { width: min(440px, calc(100vw - 32px)); }
.feedback-option { display: flex; align-items: center; gap: 10px; padding: 11px 4px; color: var(--ink); border-bottom: 1px solid var(--line); cursor: pointer; font-size: 11px; }
.feedback-option input { accent-color: var(--teal-700); }
.composer-wrap { flex: 0 0 auto; padding: 12px clamp(18px, 5vw, 72px) 18px; background: white; border-top: 1px solid var(--line); }
.composer-wrap .inline-alert { max-width: 850px; margin: 0 auto 8px; }
.composer { max-width: 850px; display: flex; align-items: flex-end; gap: 10px; margin: 0 auto; padding: 8px 8px 8px 13px; background: white; border: 1px solid var(--line-strong); border-radius: 11px; box-shadow: 0 4px 16px rgba(8,50,77,.06); }
.composer:focus-within { border-color: var(--teal-600); box-shadow: 0 0 0 3px rgba(13,148,136,.08); }
.composer textarea { min-height: 38px; max-height: 150px; flex: 1; padding: 7px 0; color: var(--ink); resize: none; background: transparent; border: 0; outline: 0; font-size: 12px; line-height: 1.6; }
.composer button { width: 38px; height: 38px; display: grid; place-items: center; color: white; background: linear-gradient(135deg, var(--teal-700), #147da1); border: 0; border-radius: 8px; cursor: pointer; }
.composer button:disabled { opacity: .45; cursor: not-allowed; }
.suggestions { display: flex; flex-wrap: wrap; justify-content: center; gap: 7px; }
.suggestions button { padding: 7px 10px; color: #386073; background: white; border: 1px solid var(--line); border-radius: 7px; cursor: pointer; font-size: 10px; }
.suggestions button:hover { color: var(--teal-700); border-color: #9ed8d2; }
@media (max-width: 820px) {
  .chat-workspace { height: calc(100vh - 240px); min-height: 0; display: block; position: relative; }
  .chat-history { position: absolute; inset: 0 auto 0 0; z-index: 5; width: min(280px, 85%); transform: translateX(-105%); transition: transform .2s; box-shadow: 8px 0 25px rgba(8,50,77,.12); }
  .history-open .chat-history { transform: translateX(0); }
  .chat-mobile-close, .chat-mobile-bar { display: flex; }
  .chat-mobile-bar { height: 45px; align-items: center; padding: 0 12px; border-bottom: 1px solid var(--line); }
  .chat-main { height: 100%; }
  .message-list { padding: 16px; }
  .composer-wrap { padding: 10px 12px 12px; }
}
</style>
