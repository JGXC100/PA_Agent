import { Radar } from 'lucide-react';

export function ScannerPage() {
  return (
    <div className="mx-auto max-w-4xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-8 text-center">
      <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
        <Radar className="h-6 w-6" />
      </div>
      <h1 className="text-lg font-semibold text-[var(--text-primary)]">全市场漏斗批扫控制台</h1>
      <p className="mx-auto mt-2 max-w-md text-sm text-[var(--text-muted)]">
        将驱动 pa_agent.scanner（预筛 / 单阶段快扫 / 4,000 股全市场漏斗），提供实时 SSE
        转化进度条、断点续扫与人民币预算熔断。
      </p>
    </div>
  );
}
