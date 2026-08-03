<script setup lang="ts">
import { computed, onMounted, ref, watch } from "vue";
import { Building2, Check, KeyRound, Plus, RefreshCw, Search, ShieldCheck, UserCog, Users, X } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import EmptyState from "../components/EmptyState.vue";
import { accessApi, type AccessCatalog, type AccessRole, type AdminUser } from "../api";
import { getErrorMessage } from "../api/client";
import { useAuthStore } from "../stores/auth";

const { t } = useI18n();
const auth = useAuthStore();
const users = ref<AdminUser[]>([]);
const catalog = ref<AccessCatalog>({ roles: [], permissions: [], departments: [] });
const loading = ref(true);
const tab = ref<"users" | "roles">("users");
const search = ref("");
const editing = ref<AdminUser | null>(null);
const creating = ref(false);
const createUsername = ref("");
const createEmail = ref("");
const createPassword = ref("");
const createConfirmPassword = ref("");
const createRoleIds = ref<string[]>([]);
const createDepartmentId = ref<string | null>(null);
const createStatus = ref(1);
const draftRoleIds = ref<string[]>([]);
const draftDepartmentId = ref<string | null>(null);
const draftStatus = ref(1);
const selectedRoleId = ref("");
const selectedPermissionIds = ref<string[]>([]);
const saving = ref(false);
const notice = ref<{ tone: "success" | "error"; text: string } | null>(null);

const filteredUsers = computed(() => users.value.filter((user) => `${user.username} ${user.email}`.toLowerCase().includes(search.value.toLowerCase())));
const selectedRole = computed(() => catalog.value.roles.find((role) => role.id === selectedRoleId.value) ?? null);
const permissionGroups = computed(() => {
  const groups = new Map<string, typeof catalog.value.permissions>();
  for (const permission of catalog.value.permissions) {
    const group = permission.code.split(":")[0] || "system";
    groups.set(group, [...(groups.get(group) ?? []), permission]);
  }
  return Array.from(groups.entries());
});

function notify(tone: "success" | "error", text: string): void { notice.value = { tone, text }; window.setTimeout(() => { notice.value = null; }, 4500); }
function departmentName(id: string | null): string { return catalog.value.departments.find((item) => item.id === id)?.name ?? t("admin.noDepartment"); }
function roleUserCount(role: AccessRole): number { return users.value.filter((user) => user.role_ids.includes(role.id)).length; }
function groupLabel(code: string): string {
  const key = `admin.permissionGroups.${code}`;
  const translated = t(key);
  return translated === key ? code : translated;
}

async function load(): Promise<void> {
  loading.value = true;
  try {
    [users.value, catalog.value] = await Promise.all([accessApi.users(), accessApi.catalog()]);
    if (!selectedRoleId.value && catalog.value.roles.length) selectedRoleId.value = catalog.value.roles[0].id;
  } catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { loading.value = false; }
}

function edit(user: AdminUser): void {
  editing.value = user;
  draftRoleIds.value = [...user.role_ids];
  draftDepartmentId.value = user.department_id;
  draftStatus.value = user.status;
}

function openCreate(): void {
  createUsername.value = ""; createEmail.value = ""; createPassword.value = ""; createConfirmPassword.value = "";
  createRoleIds.value = []; createDepartmentId.value = null; createStatus.value = 1; creating.value = true;
}

function toggleCreateRole(roleId: string): void {
  createRoleIds.value = createRoleIds.value.includes(roleId)
    ? createRoleIds.value.filter((item) => item !== roleId)
    : [...createRoleIds.value, roleId];
}

async function createUser(): Promise<void> {
  if (!createUsername.value.trim() || !createEmail.value.trim() || createPassword.value.length < 10 || createPassword.value !== createConfirmPassword.value) return;
  saving.value = true;
  try {
    const created = await accessApi.createUser({ username: createUsername.value.trim(), email: createEmail.value.trim(), password: createPassword.value, role_ids: createRoleIds.value, department_id: createDepartmentId.value, status: createStatus.value });
    users.value = [...users.value, created]; creating.value = false; notify("success", t("admin.userCreated"));
  } catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { saving.value = false; }
}

function toggleRole(roleId: string): void {
  const isSelfAdminRole = editing.value?.id === auth.user?.id && catalog.value.roles.find((role) => role.id === roleId)?.code.toUpperCase() === "ADMIN";
  if (isSelfAdminRole && draftRoleIds.value.includes(roleId)) return;
  draftRoleIds.value = draftRoleIds.value.includes(roleId) ? draftRoleIds.value.filter((item) => item !== roleId) : [...draftRoleIds.value, roleId];
}

async function saveUser(): Promise<void> {
  if (!editing.value) return; saving.value = true;
  try {
    const updated = await accessApi.updateUser(editing.value.id, { role_ids: draftRoleIds.value, department_id: draftDepartmentId.value || null, status: draftStatus.value });
    users.value = users.value.map((item) => item.id === updated.id ? updated : item);
    editing.value = null; notify("success", t("admin.userSaved"));
  } catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { saving.value = false; }
}

function togglePermission(permissionId: string): void {
  selectedPermissionIds.value = selectedPermissionIds.value.includes(permissionId)
    ? selectedPermissionIds.value.filter((item) => item !== permissionId)
    : [...selectedPermissionIds.value, permissionId];
}

async function savePermissions(): Promise<void> {
  if (!selectedRole.value) return; saving.value = true;
  try {
    const updated = await accessApi.updateRolePermissions(selectedRole.value.id, selectedPermissionIds.value);
    catalog.value.roles = catalog.value.roles.map((item) => item.id === updated.id ? updated : item);
    notify("success", t("admin.roleSaved"));
  } catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { saving.value = false; }
}

watch(selectedRole, (role) => { selectedPermissionIds.value = [...(role?.permission_ids ?? [])]; }, { immediate: true });
onMounted(load);
</script>

<template>
  <div>
    <PageHeader :title="t('admin.title')" :subtitle="t('admin.subtitle')">
      <template #actions><button class="button button-primary" @click="openCreate"><Plus :size="15" />{{ t("admin.createUser") }}</button><button class="button button-secondary" @click="load"><RefreshCw :size="15" />{{ t("common.refresh") }}</button></template>
    </PageHeader>
    <div v-if="notice" class="inline-alert" :class="notice.tone === 'success' ? 'alert-success' : 'alert-error'">{{ notice.text }}</div>
    <div class="inline-alert alert-info self-protection"><ShieldCheck :size="16" />{{ t("admin.selfProtection") }}</div>
    <div class="access-tabs"><button :class="{ active: tab === 'users' }" @click="tab = 'users'"><Users :size="16" />{{ t("admin.users") }}</button><button :class="{ active: tab === 'roles' }" @click="tab = 'roles'"><KeyRound :size="16" />{{ t("admin.roles") }}</button></div>

    <section v-if="tab === 'users'" class="card">
      <div class="card-header"><div><h2>{{ t("admin.users") }}</h2><p>{{ users.length }} users</p></div><div class="search-box"><Search :size="15" /><input v-model="search" class="input" :placeholder="t('admin.searchUser')" /></div></div>
      <div v-if="loading" class="loading-state"><span class="spinner" /></div>
      <div v-else-if="filteredUsers.length" class="table-wrap"><table class="data-table"><thead><tr><th>{{ t("admin.user") }}</th><th>{{ t("admin.department") }}</th><th>{{ t("admin.assignedRoles") }}</th><th>{{ t("admin.accountStatus") }}</th><th>{{ t("common.actions") }}</th></tr></thead><tbody><tr v-for="user in filteredUsers" :key="user.id"><td class="primary-cell"><strong>{{ user.username }}</strong><small>{{ user.email }}</small></td><td><span class="department-cell"><Building2 :size="14" />{{ departmentName(user.department_id) }}</span></td><td><div class="role-badges"><span v-for="role in user.roles" :key="role" :class="{ admin: role.toUpperCase() === 'ADMIN' }">{{ role }}</span><span v-if="!user.roles.length">—</span></div></td><td><span class="status-badge" :class="user.status === 1 ? 'status-success' : 'status-danger'"><i />{{ user.status === 1 ? t("admin.active") : t("admin.disabled") }}</span></td><td><button class="button button-secondary button-sm" @click="edit(user)"><UserCog :size="14" />{{ t("common.details") }}</button></td></tr></tbody></table></div>
      <EmptyState v-else :title="t('common.noData')" />
    </section>

    <div v-else class="grid role-layout">
      <section class="card role-catalog"><div class="card-header"><h2>{{ t("admin.roles") }}</h2><strong>{{ catalog.roles.length }}</strong></div><div class="role-list"><button v-for="role in catalog.roles" :key="role.id" :class="{ active: selectedRoleId === role.id }" @click="selectedRoleId = role.id"><span class="role-shield"><ShieldCheck :size="17" /></span><div><strong>{{ role.name }}</strong><small>{{ role.code }} · {{ t("admin.roleUsers", { count: roleUserCount(role) }) }}</small></div></button></div></section>
      <section class="card permission-editor"><template v-if="selectedRole"><div class="permission-head"><div><span class="eyebrow">{{ selectedRole.code }}</span><h2>{{ selectedRole.name }}</h2><p>{{ selectedRole.description }}</p></div><span>{{ selectedPermissionIds.length }} / {{ catalog.permissions.length }}</span></div><div class="permission-groups"><section v-for="group in permissionGroups" :key="group[0]"><h3>{{ groupLabel(group[0]) }}</h3><div class="permission-grid"><button v-for="permission in group[1]" :key="permission.id" :class="{ checked: selectedPermissionIds.includes(permission.id) }" @click="togglePermission(permission.id)"><span class="check-box"><Check v-if="selectedPermissionIds.includes(permission.id)" :size="13" /></span><span><strong>{{ permission.name }}</strong><small>{{ permission.code }}</small></span></button></div></section></div><footer class="permission-footer"><button class="button button-primary" :disabled="saving" @click="savePermissions"><ShieldCheck :size="15" />{{ t("admin.savePermissions") }}</button></footer></template><EmptyState v-else :title="t('admin.selectRole')" /></section>
    </div>

    <div v-if="editing" class="modal-backdrop" @click.self="editing = null"><section class="modal"><header class="modal-header"><div><h2>{{ t("admin.editUser") }}</h2><small>{{ editing.username }} · {{ editing.email }}</small></div><button class="icon-button" @click="editing = null"><X :size="18" /></button></header><div class="modal-body"><div class="form-field"><label>{{ t("admin.department") }}</label><select v-model="draftDepartmentId" class="select"><option :value="null">{{ t("admin.noDepartment") }}</option><option v-for="department in catalog.departments" :key="department.id" :value="department.id">{{ department.name }}</option></select></div><div class="form-field"><label>{{ t("admin.accountStatus") }}</label><select v-model.number="draftStatus" class="select" :disabled="editing.id === auth.user?.id"><option :value="1">{{ t("admin.active") }}</option><option :value="0">{{ t("admin.disabled") }}</option></select></div><div class="form-field"><label>{{ t("admin.assignedRoles") }}</label><div class="role-options"><button v-for="role in catalog.roles" :key="role.id" :class="{ checked: draftRoleIds.includes(role.id), locked: editing.id === auth.user?.id && role.code.toUpperCase() === 'ADMIN' }" @click="toggleRole(role.id)"><span class="check-box"><Check v-if="draftRoleIds.includes(role.id)" :size="13" /></span><span><strong>{{ role.name }}</strong><small>{{ role.code }}</small></span></button></div></div></div><footer class="modal-footer"><button class="button button-secondary" @click="editing = null">{{ t("common.cancel") }}</button><button class="button button-primary" :disabled="saving" @click="saveUser"><UserCog :size="15" />{{ t("admin.saveUser") }}</button></footer></section></div>

    <div v-if="creating" class="modal-backdrop" @click.self="creating = false"><section class="modal"><header class="modal-header"><div><h2>{{ t("admin.createUser") }}</h2><small>{{ t("admin.createUserHint") }}</small></div><button class="icon-button" @click="creating = false"><X :size="18" /></button></header><div class="modal-body create-user-form"><div class="form-row"><div class="form-field"><label>{{ t("login.username") }}</label><input v-model="createUsername" class="input" autocomplete="off" /></div><div class="form-field"><label>{{ t("settings.email") }}</label><input v-model="createEmail" class="input" type="email" autocomplete="off" /></div></div><div class="form-row"><div class="form-field"><label>{{ t("login.password") }}</label><input v-model="createPassword" class="input" type="password" autocomplete="new-password" /></div><div class="form-field"><label>{{ t("settings.confirmPassword") }}</label><input v-model="createConfirmPassword" class="input" type="password" autocomplete="new-password" /></div></div><p class="create-hint">{{ t("settings.passwordHint") }}</p><div class="form-row"><div class="form-field"><label>{{ t("admin.department") }}</label><select v-model="createDepartmentId" class="select"><option :value="null">{{ t("admin.noDepartment") }}</option><option v-for="department in catalog.departments" :key="department.id" :value="department.id">{{ department.name }}</option></select></div><div class="form-field"><label>{{ t("admin.accountStatus") }}</label><select v-model.number="createStatus" class="select"><option :value="1">{{ t("admin.active") }}</option><option :value="0">{{ t("admin.disabled") }}</option></select></div></div><div class="form-field"><label>{{ t("admin.assignedRoles") }}</label><div class="role-options"><button v-for="role in catalog.roles" :key="role.id" :class="{ checked: createRoleIds.includes(role.id) }" @click="toggleCreateRole(role.id)"><span class="check-box"><Check v-if="createRoleIds.includes(role.id)" :size="13" /></span><span><strong>{{ role.name }}</strong><small>{{ role.code }}</small></span></button></div></div></div><footer class="modal-footer"><button class="button button-secondary" @click="creating = false">{{ t("common.cancel") }}</button><button class="button button-primary" :disabled="saving || !createUsername.trim() || !createEmail.trim() || createPassword.length < 10 || createPassword !== createConfirmPassword" @click="createUser"><Plus :size="15" />{{ t("common.create") }}</button></footer></section></div>
  </div>
</template>

<style scoped>
.self-protection { margin-bottom: 16px; }.access-tabs { display: flex; gap: 4px; width: max-content; margin-bottom: 15px; padding: 4px; background: #e8f1f4; border-radius: 9px; }.access-tabs button { min-height: 34px; display: flex; align-items: center; gap: 7px; padding: 0 13px; color: var(--muted); background: transparent; border: 0; border-radius: 7px; cursor: pointer; font-size: 11px; font-weight: 700; }.access-tabs button.active { color: var(--teal-700); background: white; box-shadow: 0 2px 8px rgba(8,50,77,.08); }.card-header .search-box { width: min(280px, 40vw); }.department-cell { display: flex; align-items: center; gap: 6px; white-space: nowrap; }.department-cell svg { color: var(--teal-700); }.role-badges { display: flex; flex-wrap: wrap; gap: 5px; }.role-badges span { padding: 4px 7px; color: #176b9e; background: #e8f5fb; border-radius: 5px; font-size: 9px; font-weight: 700; }.role-badges span.admin { color: #087f5b; background: #e7f8f0; }
.role-layout { grid-template-columns: 310px minmax(0,1fr); align-items: start; }.role-catalog .card-header > strong { color: var(--teal-700); font-size: 12px; }.role-list { padding: 9px; }.role-list button { width: 100%; display: flex; align-items: center; gap: 12px; padding: 13px; text-align: left; background: transparent; border: 0; border-radius: 11px; cursor: pointer; }.role-list button:hover { background: #f7fbfb; }.role-list button.active { background: #eaf8f5; box-shadow: inset 3px 0 0 var(--teal-500); }.role-shield { width: 38px; height: 38px; flex: 0 0 38px; display: grid; place-items: center; color: var(--teal-700); background: white; border: 1px solid var(--line); border-radius: 11px; }.role-list button > div { min-width: 0; }.role-list strong, .role-list small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }.role-list strong { color: var(--ink); font-size: 13px; }.role-list small { margin-top: 5px; color: var(--subtle); font: 10px "Cascadia Code", Consolas, monospace; }.permission-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 22px; padding: 25px; border-bottom: 1px solid var(--line); }.permission-head h2 { margin: 8px 0; color: var(--ink); font-size: 21px; }.permission-head p { max-width: 640px; margin: 0; color: var(--muted); font-size: 12px; line-height: 1.65; }.permission-head > span { padding: 7px 10px; color: var(--teal-700); background: var(--teal-50); border-radius: 999px; font-size: 11px; font-weight: 750; }.permission-groups { display: grid; gap: 25px; padding: 25px; }.permission-groups h3 { margin: 0 0 11px; color: var(--muted); font-size: 11px; letter-spacing: .08em; text-transform: uppercase; }.permission-grid { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 10px; }.permission-grid button, .role-options button { display: flex; align-items: flex-start; gap: 10px; padding: 13px; text-align: left; background: #fafcfc; border: 1px solid var(--line); border-radius: 11px; cursor: pointer; }.permission-grid button.checked, .role-options button.checked { background: #edf9f7; border-color: #9fd8d2; }.check-box { width: 19px; height: 19px; flex: 0 0 19px; display: grid; place-items: center; color: white; background: white; border: 1px solid var(--line-strong); border-radius: 6px; }.checked .check-box { background: var(--teal-600); border-color: var(--teal-600); }.permission-grid button > span:last-child, .role-options button > span:last-child { min-width: 0; }.permission-grid strong, .permission-grid small, .role-options strong, .role-options small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }.permission-grid strong, .role-options strong { color: var(--ink); font-size: 12px; }.permission-grid small, .role-options small { margin-top: 4px; color: var(--subtle); font: 10px "Cascadia Code", Consolas, monospace; }.permission-footer { display: flex; justify-content: flex-end; padding: 16px 25px; background: var(--surface-soft); border-top: 1px solid var(--line); }.modal-header small { display: block; margin-top: 5px; color: var(--subtle); font-size: 11px; }.role-options { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 9px; }.role-options button.locked { cursor: not-allowed; opacity: .72; }
.create-user-form { display: grid; gap: 16px; }.form-row { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 12px; }.create-hint { margin: -6px 0 0; color: var(--subtle); font-size: 9px; line-height: 1.5; }
@media (max-width: 900px) { .role-layout { grid-template-columns: 1fr; }.role-list { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); }.card-header .search-box { width: 220px; } }
@media (max-width: 620px) { .card-header { min-height: auto; align-items: stretch; flex-direction: column; padding: 14px; }.card-header .search-box { width: 100%; }.permission-grid, .role-options, .role-list, .form-row { grid-template-columns: 1fr; } }
</style>
