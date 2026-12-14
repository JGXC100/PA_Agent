import {
  Activity,
  Brain,
  CheckCircle2,
  Cpu,
  FileText,
  Loader2,
  OctagonX,
  PauseCircle,
  Terminal,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import type {
  AnalysisMode,
  AnalysisStageStatus,
  ProjectedUsage,
} from '../../api/analysis';

export interface StreamingPanelProps {
  mode: AnalysisMode;
  stage: AnalysisStageStatus;
  stageMessage?: string;
  isRunning: boolean;
  stage1Reasoning: string;
  stage1Content: string;
  stage2Reasoning: string;
  stage2Content: string;
  stage1Files?: string[];
  stage2Files?: string[];
  usage: ProjectedUsage | null;
}

const STAGE_META: Record<
  AnalysisStageStatus,
  { label: string; toneClass: string; spinning: boolean }
> = {
  queued: {
    label: '排队中',
    toneClass: 'border-slate-500/35 bg-slate-500/15 text-slate-600 dark:text-slate-400',
    spinning: true,
  },
  preflight: {
    label: '拉取快照与预检',
    toneClass: 'border-sky-500/35 bg-sky-500/15 text-sky-700 dark:text-sky-400',
    spinning: true,
  },
  stage1_started: {
    label: 'Stage 1 · 市场诊断中',
    toneClass: 'border-sky-500/40 bg-sky-500/15 text-sky-700 dark:text-sky-400',
    spinning: true,
  },
  stage1_retry: {
    label: 'Stage 1 · 自动纠偏重试',
    toneClass: 'border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-400',
    spinning: true,
  },
  stage1_done: {
    label: 'Stage 1 · 诊断完成',
    toneClass: 'border-cyan-500/35 bg-cyan-500/15 text-cyan-700 dark:text-cyan-400',
    spinning: false,
  },
  stage2_started: {
    label: 'Stage 2 · 交易决策中',
    toneClass: 'border-violet-500/40 bg-violet-500/15 text-violet-700 dark:text-violet-400',
    spinning: true,
  },
  stage2_retry: {
    label: 'Stage 2 · 自动纠偏重试',
    toneClass: 'border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-400',
    spinning: true,
  },
  stage2_done: {
    label: 'Stage 2 · 决策完成',
    toneClass: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400',
    spinning: false,
  },
  fast_started: {
    label: '单阶段极速筛查中',
    toneClass: 'border-sky-500/40 bg-sky-500/15 text-sky-700 dark:text-sky-400',
    spinning: true,
  },
  fast_done: {
    label: '单阶段筛查完成',
    toneClass: 'border-emerald-500/35 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400',
    spinning: false,
  },
  completed: {
    label: '分析完成',
    toneClass: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400',
    spinning: false,
  },
  cancelled: {
    label: '已取消',
    toneClass: 'border-amber-500/40 bg-amber-500/15 text-amber-700 dark:text-amber-400',
    spinning: false,
  },
  failed: {
    label: '分析失败',
    toneClass: 'border-red-500/40 bg-red-500/15 text-red-600 dark:text-red-400',
    spinning: false,
  },
};

function formatTokenCount(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  if (n >= 10000) return `${(n / 1000).toFixed(1)}k`;
  return n.toLocaleString();
}

export function StreamingPanel({
  mode,
  stage,
  stageMessage = '',
  isRunning,
  stage1Reasoning,
  stage1Content,
  stage2Reasoning,
  stage2Content,
  stage1Files = [],
  stage2Files = [],
  usage,
}: StreamingPanelProps) {
  const [activeStageTab, setActiveStageTab] = useState<'stage1' | 'stage2'>('stage1');
  const [showContentPane, setShowContentPane] = useState<boolean>(false);
  const reasoningScrollRef = useRef<HTMLPreElement | null>(null);
  const contentScrollRef = useRef<HTMLPreElement | null>(null);

  // Auto-advance to Stage 2 tab when Stage 2 begins
  useEffect(() => {
    if (mode === 'fast') {
      setActiveStageTab('stage1');
      return;
    }
    if (stage === 'stage2_started' || stage === 'stage2_retry') {
      setActiveStageTab('stage2');
    } else if (stage === 'stage1_started' || stage === 'preflight') {
      setActiveStageTab('stage1');
    }
  }, [stage, mode]);

  const activeReasoning = activeStageTab === 'stage1' ? stage1Reasoning : stage2Reasoning;
  const activeContent = activeStageTab === 'stage1' ? stage1Content : stage2Content;
  const activeFiles = activeStageTab === 'stage1' ? stage1Files : stage2Files;

  // Keep bottom visible while streaming tokens
  useEffect(() => {
    if (!isRunning) return;
    if (reasoningScrollRef.current) {
      reasoningScrollRef.current.scrollTop = reasoningScrollRef.current.scrollHeight;
    }
  }, [activeReasoning, isRunning]);

  useEffect(() => {
    if (!isRunning || !showContentPane) return;
    if (contentScrollRef.current) {
      contentScrollRef.current.scrollTop = contentScrollRef.current.scrollHeight;
    }
  }, [activeContent, isRunning, showContentPane]);

  const meta = STAGE_META[stage] ?? STAGE_META.queued;

  return (
    <div className="flex flex-col gap-3">
      {/* Stage progress pill & status text */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2">
        <div className="flex items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${meta.toneClass}`}
          >
            {meta.spinning ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : stage === 'completed' ? (
              <CheckCircle2 className="h-3 w-3" />
            ) : stage === 'cancelled' ? (
              <PauseCircle className="h-3 w-3" />
            ) : stage === 'failed' ? (
              <OctagonX className="h-3 w-3" />
            ) : (
              <Activity className="h-3 w-3" />
            )}
            <span>{meta.label}</span>
          </span>
          {stageMessage && (
            <span className="text-[11px] text-[var(--text-secondary)]">{stageMessage}</span>
          )}
        </div>

        {/* Stage 1 / Stage 2 switcher */}
        <div className="flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-0.5 text-[11px]">
          <button
            type="button"
            onClick={() => setActiveStageTab('stage1')}
            className={[
              'rounded px-2 py-0.5 font-medium transition',
              activeStageTab === 'stage1'
                ? 'bg-sky-600 text-white'
                : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
            ].join(' ')}
          >
            {mode === 'fast' ? '单阶段快扫' : 'Stage 1 诊断'}
          </button>
          {mode === 'two_stage' && (
            <button
              type="button"
              onClick={() => setActiveStageTab('stage2')}
              className={[
                'rounded px-2 py-0.5 font-medium transition',
                activeStageTab === 'stage2'
                  ? 'bg-violet-600 text-white'
                  : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              Stage 2 决策
            </button>
          )}
        </div>
      </div>

      {/* Token & prompt-cache hit-rate readout */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5">
          <div className="flex items-center gap-1 text-[10px] text-[var(--text-muted)]">
            <Cpu className="h-3 w-3" />
            <span>总 Token</span>
          </div>
          <div className="mt-0.5 text-xs font-semibold text-[var(--text-primary)] tabular-nums">
            {usage ? formatTokenCount(usage.total_tokens) : '—'}
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5">
          <div className="text-[10px] text-[var(--text-muted)]">输入 / 输出</div>
          <div className="mt-0.5 text-xs font-semibold text-[var(--text-primary)] tabular-nums">
            {usage
              ? `${formatTokenCount(usage.prompt_tokens)} / ${formatTokenCount(usage.completion_tokens)}`
              : '—'}
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5">
          <div className="text-[10px] text-[var(--text-muted)]">Prompt 缓存命中</div>
          <div className="mt-0.5 text-xs font-semibold text-emerald-500 dark:text-emerald-400 tabular-nums">
            {usage ? `${usage.cache_hit_rate_pct.toFixed(1)}%` : '—'}
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5">
          <div className="text-[10px] text-[var(--text-muted)]">
            {usage?.cost_cny !== null && usage?.cost_cny !== undefined ? '估算费用' : '分阶段命中'}
          </div>
          <div className="mt-0.5 text-xs font-semibold text-[var(--text-primary)] tabular-nums">
            {usage?.cost_cny !== null && usage?.cost_cny !== undefined
              ? `¥${usage.cost_cny.toFixed(4)}`
              : usage &&
                  (usage.stage1_cache_hit_pct !== null || usage.stage2_cache_hit_pct !== null)
                ? `S1 ${usage.stage1_cache_hit_pct ?? '—'}% · S2 ${usage.stage2_cache_hit_pct ?? '—'}%`
                : '—'}
          </div>
        </div>
      </div>

      {/* Prompt / strategy file chips */}
      {activeFiles.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
          <span className="inline-flex items-center gap-1 text-[var(--text-muted)]">
            <FileText className="h-3 w-3" />
            提示词/策略文件:
          </span>
          {activeFiles.map((file) => (
            <span
              key={file}
              className="break-all rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 font-mono text-[var(--text-secondary)]"
            >
              {file}
            </span>
          ))}
        </div>
      )}

      {/* Reasoning stream box */}
      <div className="flex flex-col overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
        <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-[var(--border-subtle)] px-3 py-1.5 text-[11px]">
          <span className="inline-flex items-center gap-1.5 font-medium text-[var(--text-primary)]">
            <Brain className="h-3.5 w-3.5 text-sky-500" />
            <span>
              {activeStageTab === 'stage1'
                ? mode === 'fast'
                  ? '单阶段推理流'
                  : 'Stage 1 思考过程'
                : 'Stage 2 思考过程'}
            </span>
          </span>
          <button
            type="button"
            onClick={() => setShowContentPane((v) => !v)}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)] transition hover:bg-[var(--bg-panel)] hover:text-[var(--text-primary)]"
          >
            <Terminal className="h-3 w-3" />
            <span>{showContentPane ? '隐藏原始 JSON 输出' : '查看原始 JSON 输出'}</span>
          </button>
        </div>

        <pre
          ref={reasoningScrollRef}
          className="max-h-72 min-h-[140px] overflow-y-auto p-3 font-sans text-xs leading-relaxed whitespace-pre-wrap break-words text-[var(--text-secondary)]"
        >
          {activeReasoning ||
            (isRunning
              ? '正在等待模型思考流返回…'
              : '暂无推理流内容（模型未返回思考链或尚未运行）')}
        </pre>
      </div>

      {/* Collapsible structured JSON content output */}
      {showContentPane && (
        <div className="flex flex-col overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
          <div className="flex items-center gap-1.5 border-b border-[var(--border-subtle)] px-3 py-1.5 text-[11px] font-medium text-[var(--text-primary)]">
            <Terminal className="h-3.5 w-3.5 text-violet-500" />
            <span>结构化正文流 (JSON)</span>
          </div>
          <pre
            ref={contentScrollRef}
            className="max-h-60 min-h-[90px] overflow-y-auto p-3 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all text-[var(--text-secondary)]"
          >
            {activeContent || '暂无结构化输出'}
          </pre>
        </div>
      )}
    </div>
  );
}
