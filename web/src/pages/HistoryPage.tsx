import { History } from 'lucide-react';

export function HistoryPage() {
  return (
    <div className="mx-auto max-w-4xl rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-8 text-center">
      <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-sky-500/15 text-sky-500">
        <History className="h-6 w-6" />
      </div>
      <h1 className="text-lg font-semibold text-[var(--text-primary)]">历史记录与复盘</h1>
      <p className="mx-auto mt-2 max-w-md text-sm text-[var(--text-muted)]">
        将兼容读取现有 records/pending/*.json 与 .followups.jsonl，支持列表筛选、一键 K 线回放与
        FreeChatSession 流式追问。
      </p>
    </div>
  );
}
