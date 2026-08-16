<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from "vue";
import { Check, FilePlus2, FileText, RefreshCw, RotateCcw, Search, ShieldCheck, Trash2, Upload, X } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import EmptyState from "../components/EmptyState.vue";
import StatusBadge from "../components/StatusBadge.vue";
import { accessApi, documentApi, type AccessCatalog, type DocumentItem, type DocumentVisibility } from "../api";
import { getErrorMessage } from "../api/client";
import { useAuthStore } from "../stores/auth";
import { formatBytes, formatDate } from "../lib/format";

const { t } = useI18n();
const auth = useAuthStore();
const documents = ref<DocumentItem[]>([]);
const loading = ref(true);
const modalOpen = ref(false);
const selectedFile = ref<File | null>(null);
const title = ref("");
const search = ref("");
const status = ref("");
const uploading = ref(false);
const uploadCatalogLoading = ref(false);
const visibility = ref<DocumentVisibility | "">("");
const uploadDepartmentIds = ref<string[]>([]);
const uploadRoleIds = ref<string[]>([]);
const aclEditing = ref<DocumentItem | null>(null);
const aclCatalog = ref<AccessCatalog>({ roles: [], permissions: [], departments: [] });
const aclDepartmentIds = ref<string[]>([]);
const aclRoleIds = ref<string[]>([]);
const aclLoading = ref(false);
const notice = ref<{ tone: "success" | "error"; text: string } | null>(null);
let timer: number | undefined;

const statuses = computed(() => Array.from(new Set(documents.value.map((doc) => doc.status))));
const filtered = computed(() => documents.value.filter((doc) => {
  const matchText = `${doc.title} ${doc.filename}`.toLowerCase().includes(search.value.toLowerCase());
  return matchText && (!status.value || doc.status === status.value);
}));
const uploadVisibilityValid = computed(() => {
  if (visibility.value === "public") return true;
  if (visibility.value === "department") {
    return auth.isAdmin ? uploadDepartmentIds.value.length > 0 : Boolean(auth.user?.department_id);
  }
  return visibility.value === "role" && auth.isAdmin && uploadRoleIds.value.length > 0;
});

function notify(tone: "success" | "error", text: string): void { notice.value = { tone, text }; window.setTimeout(() => { notice.value = null; }, 4000); }

async function load(silent = false): Promise<void> {
  if (!silent) loading.value = true;
  try { documents.value = await documentApi.list(); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { loading.value = false; }
}

function chooseFile(event: Event): void { selectedFile.value = (event.target as HTMLInputElement).files?.[0] ?? null; }
async function openUpload(): Promise<void> {
  modalOpen.value = true;
  if (!auth.isAdmin || aclCatalog.value.departments.length || aclCatalog.value.roles.length) return;
  uploadCatalogLoading.value = true;
  try { aclCatalog.value = await accessApi.catalog(); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { uploadCatalogLoading.value = false; }
}
function closeModal(): void {
  if (uploading.value) return;
  modalOpen.value = false; selectedFile.value = null; title.value = ""; visibility.value = "";
  uploadDepartmentIds.value = []; uploadRoleIds.value = [];
}
function selectVisibility(value: DocumentVisibility): void {
  visibility.value = value;
  uploadDepartmentIds.value = [];
  uploadRoleIds.value = [];
}
function toggleUploadTarget(kind: "department" | "role", id: string): void {
  const target = kind === "department" ? uploadDepartmentIds : uploadRoleIds;
  target.value = target.value.includes(id) ? target.value.filter((item) => item !== id) : [...target.value, id];
}

async function upload(): Promise<void> {
  if (!selectedFile.value || !visibility.value || !uploadVisibilityValid.value) return;
  const departmentIds = visibility.value === "department"
    ? (auth.isAdmin ? uploadDepartmentIds.value : [auth.user?.department_id || ""].filter(Boolean))
    : [];
  const roleIds = visibility.value === "role" ? uploadRoleIds.value : [];
  uploading.value = true;
  try { await documentApi.upload(selectedFile.value, title.value.trim() || undefined, visibility.value, departmentIds, roleIds); closeModal(); notify("success", t("documents.uploadSuccess")); await load(true); }
  catch (cause) { notify("error", getErrorMessage(cause, t("documents.uploadError"))); }
  finally { uploading.value = false; }
}

async function remove(doc: DocumentItem): Promise<void> {
  if (!window.confirm(t("documents.deleteConfirm", { name: doc.title }))) return;
  try { await documentApi.remove(doc.id); notify("success", t("documents.deleteSuccess")); await load(true); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
}

async function retry(doc: DocumentItem): Promise<void> {
  try { await documentApi.retry(doc.id); notify("success", t("documents.retrySuccess")); await load(true); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
}

async function reprocess(doc: DocumentItem): Promise<void> {
  if (!window.confirm(t("documents.reprocessConfirm", { name: doc.title }))) return;
  try { await documentApi.reprocess(doc.id); notify("success", t("documents.reprocessSuccess")); await load(true); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
}

async function openAcl(doc: DocumentItem): Promise<void> {
  aclEditing.value = doc; aclLoading.value = true;
  try {
    const [catalog, acl] = await Promise.all([accessApi.catalog(), documentApi.getAcl(doc.id)]);
    aclCatalog.value = catalog; aclDepartmentIds.value = [...acl.department_ids]; aclRoleIds.value = [...acl.role_ids];
  } catch (cause) { aclEditing.value = null; notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { aclLoading.value = false; }
}
function toggleAcl(kind: "department" | "role", id: string): void {
  const target = kind === "department" ? aclDepartmentIds : aclRoleIds;
  target.value = target.value.includes(id) ? target.value.filter((item) => item !== id) : [...target.value, id];
}
async function saveAcl(): Promise<void> {
  if (!aclEditing.value) return; aclLoading.value = true;
  try { await documentApi.updateAcl(aclEditing.value.id, aclDepartmentIds.value, aclRoleIds.value); aclEditing.value = null; notify("success", t("documents.aclSaveSuccess")); }
  catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { aclLoading.value = false; }
}

onMounted(async () => { await load(); timer = window.setInterval(() => { if (documents.value.some((doc) => ["UPLOADING", "PROCESSING", "INDEXING"].includes(doc.status))) void load(true); }, 5000); });
onBeforeUnmount(() => window.clearInterval(timer));
</script>

<template>
  <div>
    <PageHeader :title="t('documents.title')" :subtitle="t('documents.subtitle')">
      <template #actions><button class="button button-secondary" @click="load()"><RefreshCw :size="15" />{{ t("common.refresh") }}</button><button v-if="auth.can('document:write')" class="button button-primary" @click="openUpload"><FilePlus2 :size="16" />{{ t("documents.upload") }}</button></template>
    </PageHeader>
    <div v-if="notice" class="inline-alert" :class="notice.tone === 'success' ? 'alert-success' : 'alert-error'">{{ notice.text }}</div>
    <div class="toolbar">
      <div class="search-box"><Search :size="16" /><input v-model="search" class="input" :placeholder="t('documents.searchPlaceholder')" /></div>
      <div class="toolbar-group"><select v-model="status" class="select compact-select"><option value="">{{ t("common.all") }} {{ t("common.status") }}</option><option v-for="item in statuses" :key="item" :value="item">{{ item }}</option></select></div>
    </div>
    <section class="card">
      <div v-if="loading" class="loading-state"><span class="spinner" /></div>
      <div v-else-if="filtered.length" class="table-wrap">
        <table class="data-table">
          <thead><tr><th>{{ t("documents.titleLabel") }}</th><th>{{ t("documents.size") }}</th><th>{{ t("common.status") }}</th><th>{{ t("documents.createdAt") }}</th><th>{{ t("common.actions") }}</th></tr></thead>
          <tbody><tr v-for="doc in filtered" :key="doc.id">
            <td class="primary-cell"><strong><FileText :size="14" class="cell-icon" />{{ doc.title }}</strong><small>{{ doc.filename }} · {{ doc.file_type }}</small></td>
            <td>{{ formatBytes(doc.file_size) }}</td><td><StatusBadge :status="doc.status" /></td><td>{{ formatDate(doc.created_at) }}</td>
            <td><div class="actions-cell"><button v-if="auth.isAdmin" class="button button-secondary button-sm" @click="openAcl(doc)"><ShieldCheck :size="13" />{{ t("documents.acl") }}</button><button v-if="auth.isAdmin && doc.status === 'FAILED'" class="button button-secondary button-sm" @click="retry(doc)"><RotateCcw :size="13" />{{ t("common.retry") }}</button><button v-if="auth.isAdmin && doc.status === 'READY'" class="button button-secondary button-sm" @click="reprocess(doc)"><RotateCcw :size="13" />{{ t("documents.reprocess") }}</button><button v-if="auth.isAdmin" class="button button-danger button-sm button-icon" :title="t('common.delete')" @click="remove(doc)"><Trash2 :size="14" /></button><span v-else>—</span></div></td>
          </tr></tbody>
        </table>
      </div>
      <EmptyState v-else :title="t('documents.empty')"><template #icon><FileText :size="24" /></template></EmptyState>
    </section>
    <p class="page-note">{{ t("documents.adminHint") }}</p>

    <div v-if="modalOpen" class="modal-backdrop" @click.self="closeModal">
      <section class="modal">
        <header class="modal-header"><h2>{{ t("documents.upload") }}</h2><button class="icon-button" @click="closeModal"><X :size="18" /></button></header>
        <div class="modal-body">
          <label class="file-picker"><input type="file" accept=".pdf,.docx,.txt,.md" @change="chooseFile" /><span class="file-picker-icon"><Upload :size="22" /></span><strong>{{ selectedFile?.name || t("documents.choose") }}</strong><small>{{ selectedFile ? formatBytes(selectedFile.size) : t("documents.supported") }}</small></label>
          <div class="form-field"><label>{{ t("documents.titleLabel") }} · {{ t("common.optional") }}</label><input v-model="title" class="input" :placeholder="t('documents.titlePlaceholder')" /></div>
          <div class="form-field">
            <label>{{ t("documents.visibility") }} · {{ t("documents.required") }}</label>
            <div class="visibility-options">
              <button :class="{ selected: visibility === 'public' }" @click="selectVisibility('public')"><ShieldCheck :size="17" /><span><strong>{{ t("documents.visibilityPublic") }}</strong><small>{{ t("documents.visibilityPublicHint") }}</small></span></button>
              <button :class="{ selected: visibility === 'department' }" :disabled="!auth.isAdmin && !auth.user?.department_id" @click="selectVisibility('department')"><ShieldCheck :size="17" /><span><strong>{{ t("documents.visibilityDepartment") }}</strong><small>{{ t("documents.visibilityDepartmentHint") }}</small></span></button>
              <button v-if="auth.isAdmin" :class="{ selected: visibility === 'role' }" @click="selectVisibility('role')"><ShieldCheck :size="17" /><span><strong>{{ t("documents.visibilityRole") }}</strong><small>{{ t("documents.visibilityRoleHint") }}</small></span></button>
            </div>
          </div>
          <div v-if="uploadCatalogLoading" class="loading-state compact-loading"><span class="spinner" /></div>
          <div v-else-if="visibility === 'department' && auth.isAdmin" class="form-field"><label>{{ t("documents.selectDepartments") }}</label><div class="acl-options"><button v-for="department in aclCatalog.departments" :key="department.id" :class="{ checked: uploadDepartmentIds.includes(department.id) }" @click="toggleUploadTarget('department', department.id)"><span class="check-box"><Check v-if="uploadDepartmentIds.includes(department.id)" :size="13" /></span><span><strong>{{ department.name }}</strong><small>{{ department.description }}</small></span></button></div></div>
          <div v-else-if="visibility === 'department'" class="inline-alert alert-info"><ShieldCheck :size="15" />{{ t("documents.currentDepartmentOnly") }}</div>
          <div v-if="visibility === 'role' && auth.isAdmin && !uploadCatalogLoading" class="form-field"><label>{{ t("documents.selectRoles") }}</label><div class="acl-options"><button v-for="role in aclCatalog.roles" :key="role.id" :class="{ checked: uploadRoleIds.includes(role.id) }" @click="toggleUploadTarget('role', role.id)"><span class="check-box"><Check v-if="uploadRoleIds.includes(role.id)" :size="13" /></span><span><strong>{{ role.code }}</strong><small>{{ role.name }}</small></span></button></div></div>
          <div v-if="visibility && !uploadVisibilityValid" class="inline-alert alert-error">{{ t("documents.visibilityTargetRequired") }}</div>
        </div>
        <footer class="modal-footer"><button class="button button-secondary" :disabled="uploading" @click="closeModal">{{ t("common.cancel") }}</button><button class="button button-primary" :disabled="!selectedFile || !visibility || !uploadVisibilityValid || uploading" @click="upload"><span v-if="uploading" class="spinner" /><Upload v-else :size="15" />{{ uploading ? t("documents.uploading") : t("documents.upload") }}</button></footer>
      </section>
    </div>
    <div v-if="aclEditing" class="modal-backdrop" @click.self="aclEditing = null">
      <section class="modal acl-modal">
        <header class="modal-header"><div><h2>{{ t("documents.aclTitle") }}</h2><small>{{ aclEditing.title }}</small></div><button class="icon-button" @click="aclEditing = null"><X :size="18" /></button></header>
        <div v-if="aclLoading" class="loading-state"><span class="spinner" /></div>
        <div v-else class="modal-body">
          <div class="inline-alert alert-info"><ShieldCheck :size="15" />{{ t("documents.aclHint") }}</div>
          <div class="form-field"><label>{{ t("admin.department") }}</label><div class="acl-options"><button v-for="department in aclCatalog.departments" :key="department.id" :class="{ checked: aclDepartmentIds.includes(department.id) }" @click="toggleAcl('department', department.id)"><span class="check-box"><Check v-if="aclDepartmentIds.includes(department.id)" :size="13" /></span><span><strong>{{ department.name }}</strong><small>{{ department.description }}</small></span></button></div></div>
          <div class="form-field"><label>{{ t("admin.assignedRoles") }}</label><div class="acl-options"><button v-for="role in aclCatalog.roles" :key="role.id" :class="{ checked: aclRoleIds.includes(role.id) }" @click="toggleAcl('role', role.id)"><span class="check-box"><Check v-if="aclRoleIds.includes(role.id)" :size="13" /></span><span><strong>{{ role.code }}</strong><small>{{ role.name }}</small></span></button></div></div>
          <div v-if="!aclDepartmentIds.length && !aclRoleIds.length" class="public-access"><ShieldCheck :size="16" />{{ t("documents.aclPublic") }}</div>
        </div>
        <footer class="modal-footer"><button class="button button-secondary" @click="aclEditing = null">{{ t("common.cancel") }}</button><button class="button button-primary" :disabled="aclLoading" @click="saveAcl"><ShieldCheck :size="15" />{{ t("common.save") }}</button></footer>
      </section>
    </div>
  </div>
</template>

<style scoped>
.compact-select { width: auto; min-width: 170px; }
.cell-icon { margin-right: 7px; color: var(--teal-700); vertical-align: -2px; }
.page-note { margin: 10px 2px; color: var(--subtle); font-size: 10px; }
.file-picker { min-height: 170px; display: flex; align-items: center; justify-content: center; flex-direction: column; padding: 22px; text-align: center; background: #f7fbfb; border: 1px dashed #9ccbc9; border-radius: 10px; cursor: pointer; }
.file-picker:hover { background: var(--teal-50); border-color: var(--teal-600); }
.file-picker input { display: none; }
.file-picker-icon { width: 45px; height: 45px; display: grid; place-items: center; margin-bottom: 10px; color: var(--teal-700); background: #def6f2; border-radius: 10px; }
.file-picker strong { color: var(--ink); font-size: 12px; overflow-wrap: anywhere; }
.file-picker small { margin-top: 6px; color: var(--muted); font-size: 10px; }
.visibility-options { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.visibility-options button { display: flex; align-items: flex-start; gap: 8px; min-height: 76px; padding: 11px; color: var(--muted); text-align: left; background: #fafcfc; border: 1px solid var(--line); border-radius: 9px; cursor: pointer; }
.visibility-options button.selected { color: var(--teal-700); background: var(--teal-50); border-color: #8fcfc8; box-shadow: 0 0 0 1px #c9ebe7 inset; }
.visibility-options button:disabled { cursor: not-allowed; opacity: .45; }
.visibility-options span { min-width: 0; }.visibility-options strong,.visibility-options small { display: block; }.visibility-options strong { color: var(--ink); font-size: 10px; }.visibility-options small { margin-top: 4px; color: var(--subtle); font-size: 9px; line-height: 1.45; }
.compact-loading { min-height: 48px; }
.modal-header small { display: block; margin-top: 4px; color: var(--subtle); font-size: 9px; }.acl-modal { width: min(680px, 100%); }.acl-options { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 8px; }.acl-options button { display: flex; align-items: flex-start; gap: 9px; padding: 10px; text-align: left; background: #fafcfc; border: 1px solid var(--line); border-radius: 8px; cursor: pointer; }.acl-options button.checked { background: #edf9f7; border-color: #9fd8d2; }.check-box { width: 18px; height: 18px; flex: 0 0 18px; display: grid; place-items: center; color: white; background: white; border: 1px solid var(--line-strong); border-radius: 5px; }.checked .check-box { background: var(--teal-600); border-color: var(--teal-600); }.acl-options button > span:last-child { min-width: 0; }.acl-options strong, .acl-options small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }.acl-options strong { color: var(--ink); font-size: 10px; }.acl-options small { margin-top: 3px; color: var(--subtle); font-size: 9px; }.public-access { display: flex; align-items: center; justify-content: center; gap: 7px; padding: 12px; color: var(--teal-700); background: var(--teal-50); border: 1px dashed #9ed8d2; border-radius: 8px; font-size: 10px; font-weight: 700; }
@media (max-width: 560px) { .acl-options, .visibility-options { grid-template-columns: 1fr; } }
</style>
