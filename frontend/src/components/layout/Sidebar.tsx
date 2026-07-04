import { NavLink } from "react-router-dom";
import { useAuthStore } from "@/stores/authStore";

const navItems = [
  { to: "/dashboard", label: "Dashboard", icon: "◈" },
  { to: "/chat", label: "Chat", icon: "◇" },
  { to: "/documents", label: "Documents", icon: "◆" },
  { to: "/gaps", label: "Knowledge Gaps", icon: "◊" },
  { to: "/evaluation", label: "Evaluation", icon: "◉" },
  { to: "/rag-debug", label: "RAG Debug", icon: "▸" },
  { to: "/traces", label: "Traces", icon: "◎" },
  { to: "/mcp", label: "MCP Tools", icon: "◌" },
];

export function Sidebar() {
  const user = useAuthStore((s) => s.user);
  const logout = useAuthStore((s) => s.logout);

  return (
    <aside className="w-56 h-full flex flex-col bg-panel border-r border-line-soft">
      {/* Logo */}
      <div className="h-14 flex items-center px-5 border-b border-line-soft">
        <span className="font-display text-heading-lg text-amber tracking-tight">
          COPILOT
        </span>
      </div>

      {/* Navigation */}
      <nav className="flex-1 py-4 px-3 space-y-1">
        {navItems.map((item) => (
          <NavLink
            key={item.to}
            to={item.to}
            className={({ isActive }) =>
              [
                "flex items-center gap-3 px-3 h-9 rounded-sm text-body-md transition-colors duration-quick",
                isActive
                  ? "bg-elevated text-ink-primary border border-line-soft"
                  : "text-ink-secondary hover:text-ink-primary hover:bg-elevated/50",
              ].join(" ")
            }
          >
            <span className="font-mono text-[14px] w-4 text-center">{item.icon}</span>
            <span>{item.label}</span>
          </NavLink>
        ))}
      </nav>

      {/* User */}
      <div className="p-3 border-t border-line-soft">
        <div className="flex items-center justify-between px-3 h-9">
          <div className="flex items-center gap-2">
            <span className="font-mono text-amber text-[12px]">◈</span>
            <span className="text-body-sm text-ink-secondary truncate">
              {user?.username ?? "User"}
            </span>
          </div>
          <button
            onClick={logout}
            className="text-ink-tertiary hover:text-ink-primary text-body-sm transition-colors"
            title="Logout"
          >
            ↗
          </button>
        </div>
      </div>
    </aside>
  );
}
