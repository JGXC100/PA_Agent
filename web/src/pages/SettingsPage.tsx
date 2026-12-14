import { Settings } from 'lucide-react';

export function SettingsPage() {
  return (
    <div className="mx-auto max-w-4xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-8 text-center">
      <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
        <Settings className="h-6 w-6" />
      </div>
      <h1 className="text-lg font-semibold text-[var(--text-primary)]">系统设置与推送测试</h1>
      <p className="mx-auto mt-2 max-w-md text-sm text-[var(--text-muted)]">
        将支持 Provider Profile 配置（API Key 脱敏托管）、默认决策档位、前复权偏好与飞书 /
        PushPlus 连通性测试。
      </p>
    </div>
  );
}
