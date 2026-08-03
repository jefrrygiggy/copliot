import { createRouter, createWebHistory } from "vue-router";
import { useAuthStore } from "../stores/auth";

export const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: "/login", name: "login", component: () => import("../views/LoginView.vue"), meta: { public: true } },
    {
      path: "/", component: () => import("../components/AppShell.vue"),
      children: [
        { path: "", redirect: "/dashboard" },
        { path: "dashboard", name: "dashboard", component: () => import("../views/DashboardView.vue") },
        { path: "chat", name: "chat", component: () => import("../views/ChatView.vue"), meta: { permission: "chat:use" } },
        { path: "documents", name: "documents", component: () => import("../views/DocumentsView.vue"), meta: { permission: "document:read" } },
        { path: "gaps", name: "gaps", component: () => import("../views/GapsView.vue"), meta: { permission: "gap:read" } },
        { path: "gaps/:id", name: "gap-detail", component: () => import("../views/GapDetailView.vue"), meta: { permission: "gap:read" } },
        { path: "evaluation", name: "evaluation", component: () => import("../views/EvaluationView.vue"), meta: { permission: "evaluation:read" } },
        { path: "rag-lab", name: "rag-lab", component: () => import("../views/RagLabView.vue"), meta: { permission: "rag:query" } },
        { path: "tools", name: "tools", component: () => import("../views/ToolsView.vue"), meta: { permission: "tool:execute" } },
        { path: "traces", name: "traces", component: () => import("../views/TracesView.vue"), meta: { permission: "observability:read" } },
        { path: "system-status", name: "system-status", component: () => import("../views/SystemStatusView.vue"), meta: { permission: "observability:read" } },
        { path: "access-guide", name: "access-guide", component: () => import("../views/AccessGuideView.vue") },
        { path: "settings", name: "settings", component: () => import("../views/SettingsView.vue") },
        { path: "admin/access", name: "access-control", component: () => import("../views/AccessControlView.vue"), meta: { admin: true } },
        { path: "admin/approvals", name: "agent-approvals", component: () => import("../views/AgentApprovalsView.vue"), meta: { admin: true } },
      ],
    },
    { path: "/:pathMatch(.*)*", redirect: "/dashboard" },
  ],
});

router.beforeEach(async (to) => {
  const auth = useAuthStore();
  if (to.meta.public) {
    // An already-authenticated user hitting /login is bounced to the app;
    // otherwise the public route renders without probing credentials (avoids a
    // failed-refresh -> redirect loop when the visitor is genuinely signed out).
    if (to.name === "login" && auth.user) return { name: "dashboard" };
    return true;
  }
  // Protected route: loadUser() re-establishes identity via the in-memory
  // access token or, on reload, the HttpOnly refresh cookie (the api client's
  // 401 interceptor refreshes transparently). Failure => not authenticated.
  try { await auth.loadUser(); }
  catch { return { name: "login", query: { redirect: to.fullPath } }; }
  if (to.meta.admin && !auth.isAdmin) return { name: "dashboard" };
  if (to.meta.permission && !auth.can(to.meta.permission)) return { name: "dashboard" };
  return true;
});
