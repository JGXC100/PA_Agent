import { FlaskConical } from 'lucide-react';

export function BacktestPage() {
  return (
    <div className="mx-auto max-w-4xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-8 text-center">
      <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
        <FlaskConical className="h-6 w-6" />
      </div>
      <h1 className="text-lg font-semibold text-[var(--text-primary)]">历史回测可视化实验室</h1>
      <p className="mx-auto mt-2 max-w-md text-sm text-[var(--text-muted)]">
        将驱动 pa_agent.backtest 严格防未来函数回测，在 K 线图上直接标注 ▲多 / ▼空
        信号、入场平仓路径与净值回撤曲线。
      </p>
    </div>
  );
}
