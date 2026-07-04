import { useAuthStore } from "@/stores/authStore";
import { PageHeader } from "@/components/ui/PageHeader";
import { Button } from "@/components/ui/Button";

export default function SettingsPage() {
  const user = useAuthStore((s) => s.user);
  const logout = useAuthStore((s) => s.logout);

  return (
    <div className="p-8">
      <PageHeader
        title="Settings"
        description="Account and system settings"
      />

      <div className="max-w-lg space-y-6">
        {/* Account info */}
        <div className="bg-panel border border-line-soft rounded-md p-4">
          <h3 className="eyebrow mb-3">Account</h3>
          <div className="space-y-2">
            <div className="flex justify-between text-body-md">
              <span className="text-ink-secondary">Username</span>
              <span className="text-ink-primary">{user?.username ?? "—"}</span>
            </div>
            <div className="flex justify-between text-body-md">
              <span className="text-ink-secondary">Email</span>
              <span className="text-ink-primary">{user?.email ?? "—"}</span>
            </div>
            <div className="flex justify-between text-body-md">
              <span className="text-ink-secondary">Roles</span>
              <span className="text-ink-primary">{user?.roles?.join(", ") ?? "—"}</span>
            </div>
          </div>
        </div>

        {/* Actions */}
        <div className="bg-panel border border-line-soft rounded-md p-4">
          <h3 className="eyebrow mb-3">Actions</h3>
          <Button variant="ghost" onClick={logout}>
            Sign Out
          </Button>
        </div>
      </div>
    </div>
  );
}
