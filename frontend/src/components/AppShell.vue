<script setup lang="ts">
import { computed, markRaw, onMounted, ref } from "vue";
import { RouterLink, RouterView, useRoute, useRouter } from "vue-router";
import {
  Activity, Bot, CheckCheck, ChevronLeft, ChevronRight, CircleGauge, FileText, FlaskConical,
  Languages, LayoutDashboard, LogOut, Menu, MessageSquareText, PanelLeftClose,
  SearchCode, ServerCog, Settings, ShieldCheck, ShieldQuestion, Sparkles, Wrench, X,
} from "@lucide/vue";
import { useI18n } from "vue-i18n";
import LanguageSwitch from "./LanguageSwitch.vue";
import { useAuthStore } from "../stores/auth";

const { t } = useI18n();
const route = useRoute();
const router = useRouter();
const auth = useAuthStore();
const collapsed = ref(localStorage.getItem("copilot_sidebar_collapsed") === "true");
const mobileOpen = ref(false);

function roleLabel(code?: string): string {
  const normalized = code?.toUpperCase() || "USER";
  const known: Record<string, string> = {
    ADMIN: "roleNames.admin", ENGINEER: "roleNames.engineer",
    KNOWLEDGE_MANAGER: "roleNames.knowledgeManager", FINANCE: "roleNames.finance",
    HR: "roleNames.hr", USER: "roleNames.user",
  };
  return known[normalized] ? t(known[normalized]) : code || t("roleNames.user");
}

const currentRoleLabel = computed(() => roleLabel(auth.user?.roles[0]));

const sections = computed(() => {
  const items = [
  { label: t("nav.overview"), items: [
    { to: "/dashboard", label: t("nav.dashboard"), icon: markRaw(LayoutDashboard) },
    ...(auth.can("chat:use") ? [{ to: "/chat", label: t("nav.chat"), icon: markRaw(MessageSquareText) }] : []),
    ...(auth.can("document:read") ? [{ to: "/documents", label: t("nav.documents"), icon: markRaw(FileText) }] : []),
  ] },
  { label: t("nav.intelligence"), items: [
    ...(auth.can("gap:read") ? [{ to: "/gaps", label: t("nav.gaps"), icon: markRaw(SearchCode) }] : []),
    ...(auth.can("evaluation:read") ? [{ to: "/evaluation", label: t("nav.evaluation"), icon: markRaw(CircleGauge) }] : []),
  ] },
  { label: t("nav.developer"), items: [
    ...(auth.can("rag:query") ? [{ to: "/rag-lab", label: t("nav.ragLab"), icon: markRaw(FlaskConical) }] : []),
    ...(auth.can("tool:execute") ? [{ to: "/tools", label: t("nav.tools"), icon: markRaw(Wrench) }] : []),
    ...(auth.can("observability:read") ? [{ to: "/traces", label: t("nav.traces"), icon: markRaw(Activity) }] : []),
    ...(auth.can("observability:read") ? [{ to: "/system-status", label: t("nav.systemStatus"), icon: markRaw(ServerCog) }] : []),
  ] },
  { label: t("nav.account"), items: [
    { to: "/access-guide", label: t("nav.accessGuide"), icon: markRaw(ShieldQuestion) },
    { to: "/settings", label: t("nav.settings"), icon: markRaw(Settings) },
  ] },
  ].filter((section) => section.items.length);
  if (auth.isAdmin) {
    items.push({ label: t("nav.admin"), items: [
      { to: "/admin/access", label: t("nav.accessControl"), icon: markRaw(ShieldCheck) },
      { to: "/admin/approvals", label: t("nav.approvals"), icon: markRaw(CheckCheck) },
    ] });
  }
  return items;
});

function toggleCollapsed(): void {
  collapsed.value = !collapsed.value;
  localStorage.setItem("copilot_sidebar_collapsed", String(collapsed.value));
}

async function signOut(): Promise<void> { await auth.logout(); await router.replace("/login"); }

onMounted(async () => {
  try { await auth.loadUser(); } catch { await router.replace("/login"); }
});
</script>

<template>
  <div class="app-layout" :class="{ 'sidebar-collapsed': collapsed }">
    <div v-if="mobileOpen" class="sidebar-scrim" @click="mobileOpen = false" />
    <aside class="sidebar" :class="{ 'mobile-open': mobileOpen }">
      <div class="brand-row">
        <RouterLink to="/dashboard" class="brand" @click="mobileOpen = false">
          <span class="brand-mark"><Sparkles :size="21" /></span>
          <span class="brand-copy"><strong>{{ t("brand.name") }}</strong><small>{{ t("brand.subtitle") }}</small></span>
        </RouterLink>
        <button class="icon-button mobile-close" :aria-label="t('common.close')" @click="mobileOpen = false"><X :size="20" /></button>
      </div>

      <nav class="sidebar-nav">
        <section v-for="section in sections" :key="section.label" class="nav-section">
          <p>{{ section.label }}</p>
          <RouterLink
            v-for="item in section.items" :key="item.to" :to="item.to" class="nav-item"
            :class="{ active: route.path === item.to || route.path.startsWith(`${item.to}/`) }" :title="collapsed ? item.label : undefined"
            @click="mobileOpen = false"
          >
            <component :is="item.icon" :size="19" /><span>{{ item.label }}</span><ChevronRight class="nav-chevron" :size="15" />
          </RouterLink>
        </section>
      </nav>

      <div class="sidebar-footer">
        <div class="user-card">
          <span class="avatar">{{ auth.user?.username?.slice(0, 1).toUpperCase() || "U" }}</span>
          <span class="user-copy"><strong>{{ auth.user?.username || "—" }}</strong><small>{{ currentRoleLabel }}</small></span>
        </div>
        <button class="collapse-button" :aria-label="collapsed ? t('nav.expand') : t('nav.collapse')" @click="toggleCollapsed">
          <PanelLeftClose v-if="!collapsed" :size="18" /><ChevronRight v-else :size="18" /><span>{{ t("nav.collapse") }}</span>
        </button>
      </div>
    </aside>

    <div class="main-column">
      <header class="topbar">
        <button class="icon-button menu-button" :aria-label="t('topbar.openMenu')" @click="mobileOpen = true"><Menu :size="21" /></button>
        <div class="topbar-context"><Bot :size="18" /><span>{{ t("topbar.greeting", { name: auth.user?.username || "…" }) }}</span></div>
        <div class="topbar-actions">
          <button class="role-chip" @click="router.push('/access-guide')"><ShieldCheck :size="14" />{{ currentRoleLabel }}</button>
          <LanguageSwitch />
          <button class="icon-button logout-button" :title="t('topbar.logout')" @click="signOut"><LogOut :size="18" /></button>
        </div>
      </header>
      <main class="page-content"><RouterView /></main>
    </div>
  </div>
</template>
