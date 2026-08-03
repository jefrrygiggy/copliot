<script setup lang="ts">
import { computed, markRaw, type Component } from "vue";
import {
  CheckCircle2, Code2, LibraryBig, LockKeyhole, ShieldCheck, UserRound,
} from "@lucide/vue";
import { useI18n } from "vue-i18n";
import PageHeader from "../components/PageHeader.vue";
import { useAuthStore } from "../stores/auth";

interface RoleProfile {
  code: string;
  icon: Component;
  name: string;
  summary: string;
  tasks: string[];
}

const { t } = useI18n();
const auth = useAuthStore();

const roleProfiles = computed<RoleProfile[]>(() => [
  {
    code: "BUSINESS",
    icon: markRaw(UserRound),
    name: t("accessGuide.roles.business.name"),
    summary: t("accessGuide.roles.business.summary"),
    tasks: [t("accessGuide.tasks.ask"), t("accessGuide.tasks.readScoped")],
  },
  {
    code: "KNOWLEDGE_MANAGER",
    icon: markRaw(LibraryBig),
    name: t("accessGuide.roles.knowledge.name"),
    summary: t("accessGuide.roles.knowledge.summary"),
    tasks: [t("accessGuide.tasks.manageDocs"), t("accessGuide.tasks.contentBacklog"), t("accessGuide.tasks.evaluate")],
  },
  {
    code: "ENGINEER",
    icon: markRaw(Code2),
    name: t("accessGuide.roles.engineer.name"),
    summary: t("accessGuide.roles.engineer.summary"),
    tasks: [t("accessGuide.tasks.ragLab"), t("accessGuide.tasks.mcp"), t("accessGuide.tasks.observe")],
  },
  {
    code: "ADMIN",
    icon: markRaw(ShieldCheck),
    name: t("accessGuide.roles.admin.name"),
    summary: t("accessGuide.roles.admin.summary"),
    tasks: [t("accessGuide.tasks.manageUsers"), t("accessGuide.tasks.manageRoles"), t("accessGuide.tasks.fullAccess")],
  },
]);

const normalizedRoles = computed(() => auth.user?.roles.map((role) => role.toUpperCase()) ?? []);
function isCurrentRole(code: string): boolean {
  if (code === "BUSINESS") return normalizedRoles.value.some((role) => ["FINANCE", "HR", "USER"].includes(role));
  return normalizedRoles.value.includes(code);
}

function permissionLabel(code: string): string {
  const key = `accessGuide.permissions.${code.replace(":", "_")}`;
  const translated = t(key);
  return translated === key ? code : translated;
}
</script>

<template>
  <div>
    <PageHeader :title="t('accessGuide.title')" :subtitle="t('accessGuide.subtitle')" />

    <section class="current-access">
      <div class="current-access-copy">
        <span class="current-icon"><LockKeyhole :size="24" /></span>
        <div>
          <span class="section-kicker">{{ t("accessGuide.current") }}</span>
          <h2>{{ auth.user?.username }}</h2>
          <p>{{ t("accessGuide.currentHint") }}</p>
        </div>
      </div>
      <div class="current-summary">
        <div><strong>{{ auth.user?.roles.length ?? 0 }}</strong><span>{{ t("accessGuide.roleCount") }}</span></div>
        <div><strong>{{ auth.user?.permissions.length ?? 0 }}</strong><span>{{ t("accessGuide.permissionCount") }}</span></div>
      </div>
      <div class="permission-cloud">
        <span v-for="permission in auth.user?.permissions" :key="permission">
          <CheckCircle2 :size="13" />{{ permissionLabel(permission) }}
        </span>
        <span v-if="!auth.user?.permissions.length">{{ t("accessGuide.noPermissions") }}</span>
      </div>
    </section>

    <div class="role-intro">
      <div><span class="section-kicker">{{ t("accessGuide.model") }}</span><h2>{{ t("accessGuide.modelTitle") }}</h2></div>
      <p>{{ t("accessGuide.modelHint") }}</p>
    </div>

    <div class="role-grid">
      <article v-for="profile in roleProfiles" :key="profile.code" class="role-profile" :class="{ current: isCurrentRole(profile.code) }">
        <div class="role-profile-head">
          <span class="role-profile-icon"><component :is="profile.icon" :size="22" /></span>
          <span v-if="isCurrentRole(profile.code)" class="current-badge">{{ t("accessGuide.yours") }}</span>
        </div>
        <h3>{{ profile.name }}</h3>
        <p>{{ profile.summary }}</p>
        <ul><li v-for="task in profile.tasks" :key="task"><CheckCircle2 :size="15" />{{ task }}</li></ul>
      </article>
    </div>

    <section class="backlog-note">
      <span class="role-profile-icon"><LibraryBig :size="22" /></span>
      <div><h2>{{ t("accessGuide.backlogTitle") }}</h2><p>{{ t("accessGuide.backlogDescription") }}</p></div>
    </section>
  </div>
</template>

<style scoped>
.current-access { position: relative; overflow: hidden; display: grid; grid-template-columns: minmax(280px, 1.4fr) auto; gap: 24px; padding: 28px; color: white; background: linear-gradient(125deg, #0b3c5c 0%, #096a73 58%, #0f8f7e 100%); border: 1px solid rgba(255,255,255,.16); border-radius: 22px; box-shadow: 0 22px 60px rgba(8,70,86,.18); }
.current-access::after { content: ""; position: absolute; width: 320px; height: 320px; right: -130px; top: -190px; border: 1px solid rgba(255,255,255,.16); border-radius: 50%; box-shadow: 0 0 0 45px rgba(255,255,255,.035), 0 0 0 90px rgba(255,255,255,.025); }
.current-access-copy { position: relative; z-index: 1; display: flex; align-items: flex-start; gap: 16px; }
.current-icon { width: 52px; height: 52px; flex: 0 0 52px; display: grid; place-items: center; background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.17); border-radius: 15px; }
.section-kicker { display: block; color: #7eead9; font-size: 11px; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; }
.current-access h2 { margin: 6px 0 4px; font-size: 25px; letter-spacing: -.025em; }.current-access p { margin: 0; color: #bce0e3; font-size: 13px; line-height: 1.7; }
.current-summary { position: relative; z-index: 1; display: flex; gap: 12px; }.current-summary > div { min-width: 112px; padding: 14px 16px; background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.12); border-radius: 14px; }.current-summary strong, .current-summary span { display: block; }.current-summary strong { font-size: 24px; }.current-summary span { margin-top: 4px; color: #bce0e3; font-size: 11px; }
.permission-cloud { position: relative; z-index: 1; grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 8px; padding-top: 20px; border-top: 1px solid rgba(255,255,255,.12); }.permission-cloud span { display: inline-flex; align-items: center; gap: 6px; padding: 7px 10px; color: #eafffb; background: rgba(255,255,255,.09); border-radius: 999px; font-size: 11px; }
.role-intro { display: flex; align-items: end; justify-content: space-between; gap: 30px; margin: 38px 2px 18px; }.role-intro .section-kicker { color: var(--teal-700); }.role-intro h2 { margin: 7px 0 0; color: var(--ink); font-size: 22px; }.role-intro p { max-width: 560px; margin: 0; color: var(--muted); font-size: 13px; line-height: 1.7; }
.role-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }.role-profile { min-height: 285px; padding: 20px; background: rgba(255,255,255,.9); border: 1px solid var(--line); border-radius: 18px; box-shadow: var(--shadow-sm); }.role-profile.current { border-color: #63cbbb; box-shadow: 0 0 0 3px rgba(20,184,166,.10), 0 16px 40px rgba(8,73,90,.10); }.role-profile-head { display: flex; align-items: center; justify-content: space-between; }.role-profile-icon { width: 44px; height: 44px; display: grid; place-items: center; color: #0c7b74; background: linear-gradient(145deg, #e4faf6, #eaf5fb); border: 1px solid #cfece8; border-radius: 13px; }.current-badge { padding: 5px 8px; color: #08766d; background: #dff8f3; border-radius: 999px; font-size: 10px; font-weight: 800; }.role-profile h3 { margin: 18px 0 8px; color: var(--ink); font-size: 16px; }.role-profile > p { min-height: 62px; margin: 0; color: var(--muted); font-size: 12px; line-height: 1.7; }.role-profile ul { display: grid; gap: 9px; margin: 18px 0 0; padding: 16px 0 0; border-top: 1px solid var(--line); list-style: none; }.role-profile li { display: flex; align-items: flex-start; gap: 7px; color: #3e596c; font-size: 11px; line-height: 1.45; }.role-profile li svg { flex: 0 0 auto; color: var(--teal-600); margin-top: 1px; }
.backlog-note { display: flex; align-items: flex-start; gap: 15px; margin-top: 18px; padding: 21px; background: linear-gradient(135deg, #f7fbff, #f1fbf8); border: 1px solid #d4e9e8; border-radius: 18px; }.backlog-note h2 { margin: 1px 0 6px; color: var(--ink); font-size: 15px; }.backlog-note p { margin: 0; color: var(--muted); font-size: 12px; line-height: 1.7; }
@media (max-width: 1250px) { .role-grid { grid-template-columns: repeat(3, minmax(0,1fr)); } }
@media (max-width: 760px) { .current-access { grid-template-columns: 1fr; }.current-summary { justify-content: stretch; }.current-summary > div { flex: 1; }.role-intro { align-items: flex-start; flex-direction: column; gap: 8px; }.role-grid { grid-template-columns: 1fr; }.role-profile { min-height: auto; }.role-profile > p { min-height: auto; } }
</style>
