<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { useRouter } from "vue-router";
import { AtSign, CheckCircle2, Code2, Globe2, KeyRound, Languages, LockKeyhole, LogOut, Save, Server, SlidersHorizontal, UserRound } from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import { setLocale, type AppLocale } from "../i18n";
import { useAuthStore } from "../stores/auth";
import { authApi, healthApi, settingsApi, type RuntimeSetting } from "../api";
import { getErrorMessage } from "../api/client";

const { t, locale } = useI18n({ useScope: "global" });
const auth = useAuthStore();
const router = useRouter();
const healthy = ref(false);
const currentPassword = ref("");
const newPassword = ref("");
const confirmPassword = ref("");
const changingPassword = ref(false);
const runtimeSettings = ref<RuntimeSetting[]>([]);
const settingDrafts = ref<Record<string, unknown>>({});
const savingSettings = ref(false);
const notice = ref<{ tone: "success" | "error"; text: string } | null>(null);
const currentLocale = computed({ get: () => locale.value, set: (value: string) => setLocale(value as AppLocale) });
const passwordValid = computed(() => currentPassword.value.length > 0 && newPassword.value.length >= 10 && newPassword.value === confirmPassword.value);

function notify(tone: "success" | "error", text: string): void {
  notice.value = { tone, text };
  window.setTimeout(() => { notice.value = null; }, 5000);
}

async function logout(): Promise<void> { await auth.logout(); await router.replace("/login"); }

async function changePassword(): Promise<void> {
  if (!passwordValid.value) return;
  changingPassword.value = true;
  try {
    await authApi.changePassword(currentPassword.value, newPassword.value, confirmPassword.value);
    notify("success", t("settings.passwordChanged"));
    window.setTimeout(() => { void logout(); }, 900);
  } catch (cause) { notify("error", getErrorMessage(cause, t("settings.passwordFailed"))); }
  finally { changingPassword.value = false; }
}

function coerceSetting(setting: RuntimeSetting): unknown {
  const value = settingDrafts.value[setting.key];
  if (setting.value_type === "int") return Number.parseInt(String(value), 10);
  if (setting.value_type === "float") return Number.parseFloat(String(value));
  if (setting.value_type === "bool") return value === true || value === "true";
  return value;
}

async function loadSettings(): Promise<void> {
  try {
    runtimeSettings.value = await settingsApi.list();
    settingDrafts.value = Object.fromEntries(runtimeSettings.value.map((item) => [item.key, item.value]));
  } catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
}

async function saveSettings(): Promise<void> {
  savingSettings.value = true;
  try {
    const changed = runtimeSettings.value.filter((item) => coerceSetting(item) !== item.value);
    if (!changed.length) { notify("success", t("settings.noChanges")); return; }
    runtimeSettings.value = await settingsApi.update(changed.map((item) => ({ key: item.key, value: coerceSetting(item), expected_version: item.version })));
    settingDrafts.value = Object.fromEntries(runtimeSettings.value.map((item) => [item.key, item.value]));
    notify("success", t("settings.systemSaved"));
  } catch (cause) { notify("error", getErrorMessage(cause, t("common.failed"))); }
  finally { savingSettings.value = false; }
}

onMounted(async () => {
  const results = await Promise.allSettled([healthApi.readiness(), loadSettings()]);
  healthy.value = results[0].status === "fulfilled";
});
</script>

<template>
  <div>
    <PageHeader :title="t('settings.title')" :subtitle="t('settings.subtitle')" />
    <div v-if="notice" class="inline-alert" :class="notice.tone === 'success' ? 'alert-success' : 'alert-error'">{{ notice.text }}</div>
    <div class="grid settings-grid">
      <section class="card settings-card">
        <div class="card-header"><h2>{{ t("settings.account") }}</h2></div>
        <div class="settings-list">
          <div><span class="setting-icon"><UserRound :size="17" /></span><span><small>{{ t("settings.username") }}</small><strong>{{ auth.user?.username ?? "—" }}</strong></span></div>
          <div><span class="setting-icon"><AtSign :size="17" /></span><span><small>{{ t("settings.email") }}</small><strong>{{ auth.user?.email ?? "—" }}</strong></span></div>
          <div><span class="setting-icon"><KeyRound :size="17" /></span><span><small>{{ t("settings.role") }}</small><strong>{{ auth.user?.roles.join(" · ") || "USER" }}</strong></span></div>
        </div>
        <div class="settings-footer"><button class="button button-danger" @click="logout"><LogOut :size="15" />{{ t("topbar.logout") }}</button></div>
      </section>

      <section class="card settings-card">
        <div class="card-header"><h2>{{ t("settings.passwordTitle") }}</h2><LockKeyhole :size="17" /></div>
        <div class="form-stack">
          <label class="form-field"><span>{{ t("settings.currentPassword") }}</span><input v-model="currentPassword" class="input" type="password" autocomplete="current-password" /></label>
          <label class="form-field"><span>{{ t("settings.newPassword") }}</span><input v-model="newPassword" class="input" type="password" autocomplete="new-password" /></label>
          <label class="form-field"><span>{{ t("settings.confirmPassword") }}</span><input v-model="confirmPassword" class="input" type="password" autocomplete="new-password" /></label>
          <p class="field-hint">{{ t("settings.passwordHint") }}</p>
        </div>
        <div class="settings-footer action-footer"><button class="button button-primary" :disabled="!passwordValid || changingPassword" @click="changePassword"><LockKeyhole :size="15" />{{ t("settings.changePassword") }}</button></div>
      </section>

      <section class="card settings-card">
        <div class="card-header"><h2>{{ t("settings.language") }}</h2></div>
        <div class="language-setting"><span class="large-setting-icon"><Languages :size="23" /></span><div><strong>{{ t("settings.language") }}</strong><p>{{ t("settings.languageHint") }}</p><select v-model="currentLocale" class="select"><option value="zh-CN">简体中文</option><option value="en-US">English</option></select></div></div>
      </section>

      <section class="card settings-card">
        <div class="card-header"><h2>{{ t("settings.system") }}</h2><span class="connection-state" :class="{ healthy }"><CheckCircle2 :size="14" />{{ healthy ? t("common.online") : t("common.offline") }}</span></div>
        <div class="settings-list"><div><span class="setting-icon"><Server :size="17" /></span><span><small>{{ t("settings.api") }}</small><strong class="mono">/api/v1</strong></span></div><div><span class="setting-icon"><KeyRound :size="17" /></span><span><small>{{ t("settings.auth") }}</small><strong>{{ t("settings.authValue") }}</strong></span></div></div>
      </section>

      <section class="card runtime-card">
        <div class="card-header"><div><h2>{{ t("settings.runtimeTitle") }}</h2><p>{{ t("settings.runtimeHint") }}</p></div><SlidersHorizontal :size="18" /></div>
        <div class="runtime-list">
          <label v-for="setting in runtimeSettings" :key="setting.key" class="runtime-setting">
            <span><strong>{{ setting.key }}</strong><small>{{ setting.description }}</small></span>
            <select v-if="setting.choices" v-model="settingDrafts[setting.key]" class="select" :disabled="!auth.isAdmin"><option v-for="choice in setting.choices" :key="choice" :value="choice">{{ choice }}</option></select>
            <select v-else-if="setting.value_type === 'bool'" v-model="settingDrafts[setting.key]" class="select" :disabled="!auth.isAdmin"><option :value="true">true</option><option :value="false">false</option></select>
            <input v-else-if="setting.value_type === 'int' || setting.value_type === 'float'" v-model="settingDrafts[setting.key]" class="input" type="number" :min="setting.minimum ?? undefined" :max="setting.maximum ?? undefined" :step="setting.value_type === 'float' ? 0.05 : 1" :disabled="!auth.isAdmin" />
            <input v-else v-model="settingDrafts[setting.key]" class="input" :disabled="!auth.isAdmin" />
          </label>
        </div>
        <div class="settings-footer action-footer"><span v-if="!auth.isAdmin">{{ t("common.adminOnly") }}</span><button v-else class="button button-primary" :disabled="savingSettings" @click="saveSettings"><Save :size="15" />{{ t("common.save") }}</button></div>
      </section>

      <section class="card settings-card"><div class="card-header"><h2>{{ t("settings.about") }}</h2></div><div class="settings-list"><div><span class="setting-icon"><Globe2 :size="17" /></span><span><small>{{ t("settings.version") }}</small><strong>2.0.0</strong></span></div><div><span class="setting-icon"><Code2 :size="17" /></span><span><small>{{ t("settings.stack") }}</small><strong>{{ t("settings.stackValue") }}</strong></span></div></div></section>
    </div>
  </div>
</template>

<style scoped>
.settings-grid { grid-template-columns: repeat(2, minmax(0,1fr)); align-items: start; }.settings-list > div { display: flex; align-items: center; gap: 12px; padding: 14px 18px; border-bottom: 1px solid #edf3f5; }.settings-list > div:last-child { border: 0; }.setting-icon { width: 34px; height: 34px; flex: 0 0 34px; display: grid; place-items: center; color: var(--teal-700); background: var(--teal-50); border-radius: 8px; }.settings-list > div > span:last-child { min-width: 0; display: flex; flex-direction: column; gap: 3px; }.settings-list small { color: var(--subtle); font-size: 9px; }.settings-list strong { color: var(--ink); font-size: 11px; overflow-wrap: anywhere; }.settings-footer { padding: 13px 18px; background: var(--surface-soft); border-top: 1px solid var(--line); }.action-footer { min-height: 58px; display: flex; align-items: center; justify-content: flex-end; gap: 12px; color: var(--subtle); font-size: 10px; }.language-setting { display: flex; align-items: flex-start; gap: 15px; padding: 22px; }.large-setting-icon { width: 48px; height: 48px; flex: 0 0 48px; display: grid; place-items: center; color: var(--teal-700); background: var(--teal-50); border-radius: 12px; }.language-setting > div { flex: 1; }.language-setting strong { color: var(--ink); font-size: 12px; }.language-setting p { margin: 5px 0 14px; color: var(--muted); font-size: 10px; line-height: 1.5; }.connection-state { display: inline-flex; align-items: center; gap: 5px; color: var(--danger); font-size: 9px; font-weight: 700; }.connection-state.healthy { color: var(--success); }.form-stack { display: grid; gap: 13px; padding: 20px; }.form-field { display: grid; gap: 6px; }.form-field > span { color: var(--muted); font-size: 10px; font-weight: 700; }.field-hint { margin: 0; color: var(--subtle); font-size: 9px; line-height: 1.55; }.runtime-card { grid-column: 1 / -1; }.runtime-card .card-header p { margin: 4px 0 0; color: var(--subtle); font-size: 10px; }.runtime-list { display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 0 20px; padding: 8px 20px; }.runtime-setting { min-width: 0; display: grid; grid-template-columns: minmax(0,1fr) 180px; align-items: center; gap: 18px; padding: 14px 0; border-bottom: 1px solid var(--line); }.runtime-setting > span { min-width: 0; }.runtime-setting strong,.runtime-setting small { display: block; }.runtime-setting strong { color: var(--ink); font: 10px "Cascadia Code",Consolas,monospace; }.runtime-setting small { margin-top: 5px; color: var(--subtle); font-size: 9px; line-height: 1.45; }
@media (max-width: 900px) { .runtime-list { grid-template-columns: 1fr; } }
@media (max-width: 800px) { .settings-grid { grid-template-columns: 1fr; }.runtime-card { grid-column: auto; }.runtime-setting { grid-template-columns: 1fr; gap: 8px; } }
</style>
