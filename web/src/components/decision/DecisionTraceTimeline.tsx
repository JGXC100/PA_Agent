import {
  ChevronDown,
  ChevronRight,
  Flag,
  GitBranch,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';

import type { ProjectedTrace, ProjectedTraceNode } from '../../api/analysis';

export interface DecisionTraceTimelineProps {
  trace: ProjectedTrace | null;
}

function answerBadgeClass(answer: string, skipped: boolean): string {
  if (skipped) {
    return 'border-slate-500/30 bg-slate-500/10 text-slate-600 dark:text-slate-400';
  }
  const base = answer.split('（', 1)[0] ?? answer;
  if (base === '是') {
    return 'border-emerald-500/35 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400';
  }
  if (base === '否') {
    return 'border-red-500/35 bg-red-500/15 text-red-600 dark:text-red-400';
  }
  if (base === '等待' || base === '中性') {
    return 'border-amber-500/35 bg-amber-500/15 text-amber-700 dark:text-amber-400';
  }
  return 'border-sky-500/35 bg-sky-500/15 text-sky-700 dark:text-sky-400';
}

function terminalToneClass(outcome: string): string {
  if (outcome === 'trade') {
    return 'border-emerald-500/45 bg-emerald-500/15 text-emerald-700 dark:text-emerald-400';
  }
  if (outcome === 'reject') {
    return 'border-red-500/45 bg-red-500/15 text-red-600 dark:text-red-400';
  }
  if (outcome === 'wait') {
    return 'border-amber-500/45 bg-amber-500/15 text-amber-700 dark:text-amber-400';
  }
  return 'border-sky-500/45 bg-sky-500/15 text-sky-700 dark:text-sky-400';
}

function NodeSourceBadge({ node }: { node: ProjectedTraceNode }) {
  if (node.source === 'program_override') {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-violet-500/45 bg-violet-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-violet-700 dark:text-violet-400">
        <ShieldAlert className="h-3 w-3" />
        <span>Stage Adjudicator 覆写</span>
      </span>
    );
  }
  if (node.source === 'ai_override') {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-amber-500/45 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-400">
        <Sparkles className="h-3 w-3" />
        <span>AI 覆写程序</span>
      </span>
    );
  }
  if (node.source === 'program') {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-cyan-500/35 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] font-medium text-cyan-700 dark:text-cyan-400">
        <ShieldCheck className="h-3 w-3" />
        <span>程序判定</span>
      </span>
    );
  }
  return (
    <span className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[10px] text-[var(--text-muted)]">
      AI
    </span>
  );
}

export function DecisionTraceTimeline({ trace }: DecisionTraceTimelineProps) {
  const [expandedSections, setExpandedSections] = useState<Record<number, boolean>>({});
  const [onlyHighlights, setOnlyHighlights] = useState<boolean>(false);

  // Initialize default expanded state whenever trace updates:
  // open all sections if compact, otherwise auto-open sections with overrides or terminal node.
  useEffect(() => {
    if (!trace || trace.sections.length === 0) {
      setExpandedSections({});
      return;
    }
    const next: Record<number, boolean> = {};
    const expandAll = trace.total_nodes <= 8;
    for (const sec of trace.sections) {
      next[sec.section_num] =
        expandAll || sec.override_count > 0 || sec.has_terminal || sec.section_num <= 2;
    }
    setExpandedSections(next);
  }, [trace]);

  const visibleSections = useMemo(() => {
    if (!trace) return [];
    if (!onlyHighlights) return trace.sections;
    return trace.sections
      .map((sec) => ({
        ...sec,
        nodes: sec.nodes.filter(
          (n) => n.is_program_override || n.is_terminal || n.program_adjudicated,
        ),
      }))
      .filter((sec) => sec.nodes.length > 0);
  }, [trace, onlyHighlights]);

  if (!trace || (trace.total_nodes === 0 && !trace.terminal)) {
    return (
      <div className="flex flex-col items-center justify-center gap-2 py-10 text-center text-xs text-[var(--text-muted)]">
        <GitBranch className="h-6 w-6 opacity-50" />
        <p>完成两阶段分析后，此处将按 §1–§14 顺序展示可折叠决策节点时间线。</p>
      </div>
    );
  }

  const allExpanded =
    visibleSections.length > 0 &&
    visibleSections.every((sec) => Boolean(expandedSections[sec.section_num]));

  const toggleAll = () => {
    const target = !allExpanded;
    const next: Record<number, boolean> = {};
    for (const sec of trace.sections) {
      next[sec.section_num] = target;
    }
    setExpandedSections(next);
  };

  const toggleSection = (sectionNum: number) => {
    setExpandedSections((prev) => ({
      ...prev,
      [sectionNum]: !prev[sectionNum],
    }));
  };

  return (
    <div className="flex flex-col gap-3">
      {/* Header summary bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-[11px]">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold text-[var(--text-primary)]">
            §1–§14 决策链路 · {trace.total_nodes} 节点
          </span>
          {trace.gate_result && (
            <span className="rounded border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[10px] text-[var(--text-secondary)]">
              闸门: {trace.gate_result}
            </span>
          )}
          {trace.gate_shortcircuited && (
            <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-400">
              闸门短路（跳过 Stage 2）
            </span>
          )}
          {trace.override_count > 0 && (
            <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-400">
              覆写 {trace.override_count}
            </span>
          )}
        </div>

        {trace.total_nodes > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={() => setOnlyHighlights((v) => !v)}
              className={[
                'rounded border px-2 py-0.5 text-[10px] font-medium transition',
                onlyHighlights
                  ? 'border-amber-500/45 bg-amber-500/15 text-amber-700 dark:text-amber-400'
                  : 'border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
              ].join(' ')}
            >
              仅看程序/覆写/终局
            </button>
            <button
              type="button"
              onClick={toggleAll}
              className="rounded border border-[var(--border-subtle)] px-2 py-0.5 text-[10px] text-[var(--text-secondary)] transition hover:text-[var(--text-primary)]"
            >
              {allExpanded ? '全部折叠' : '全部展开'}
            </button>
          </div>
        )}
      </div>

      {/* Collapsible §1–§14 section groups */}
      {visibleSections.length > 0 ? (
        <div className="space-y-2">
          {visibleSections.map((sec) => {
            const isOpen = Boolean(expandedSections[sec.section_num]);
            return (
              <section
                key={sec.section_num}
                className={[
                  'overflow-hidden rounded-lg border bg-[var(--bg-elevated)]',
                  sec.has_terminal
                    ? 'border-sky-500/45'
                    : sec.override_count > 0
                      ? 'border-amber-500/35'
                      : 'border-[var(--border-subtle)]',
                ].join(' ')}
              >
                <button
                  type="button"
                  onClick={() => toggleSection(sec.section_num)}
                  className="flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-xs transition hover:bg-[var(--bg-panel)]/60"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    {isOpen ? (
                      <ChevronDown className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
                    )}
                    <span className="font-mono text-[11px] font-bold text-sky-500 dark:text-sky-400">
                      {sec.section_label}
                    </span>
                    <span className="truncate font-medium text-[var(--text-primary)]">
                      {sec.title}
                    </span>
                    <span className="shrink-0 rounded bg-[var(--bg-panel)] px-1.5 py-0.5 text-[10px] text-[var(--text-muted)]">
                      {sec.phase === 'gate' ? '闸门' : '策略'}
                    </span>
                  </div>

                  <div className="flex shrink-0 items-center gap-1.5 text-[10px]">
                    {sec.override_count > 0 && (
                      <span className="rounded bg-amber-500/15 px-1.5 py-0.5 font-medium text-amber-700 dark:text-amber-400">
                        覆写 {sec.override_count}
                      </span>
                    )}
                    {sec.has_terminal && (
                      <span className="rounded bg-sky-500/15 px-1.5 py-0.5 font-semibold text-sky-700 dark:text-sky-400">
                        终局
                      </span>
                    )}
                    <span className="text-[var(--text-muted)] tabular-nums">
                      {sec.nodes.length} 项
                    </span>
                  </div>
                </button>

                {isOpen && (
                  <div className="space-y-2 border-t border-[var(--border-subtle)] bg-[var(--bg-panel)]/50 p-2.5">
                    {sec.nodes.map((node) => (
                      <div
                        key={`${node.phase}:${node.step}:${node.node_id}`}
                        className={[
                          'rounded-lg border p-2.5 text-xs transition',
                          node.is_terminal
                            ? 'border-sky-500/60 bg-sky-500/10 ring-1 ring-sky-500/30'
                            : node.is_program_override
                              ? 'border-amber-500/50 bg-amber-500/5'
                              : 'border-[var(--border-subtle)] bg-[var(--bg-panel)]',
                        ].join(' ')}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-mono text-[11px] font-bold text-sky-500 dark:text-sky-400">
                              §{node.node_id}
                            </span>
                            <span
                              className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${answerBadgeClass(
                                node.answer_display || node.answer,
                                node.skipped,
                              )}`}
                            >
                              {node.answer_display || node.answer || '—'}
                            </span>
                            {node.bar_range && (
                              <span className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
                                {node.bar_range}
                              </span>
                            )}
                          </div>

                          <div className="flex flex-wrap items-center gap-1">
                            <NodeSourceBadge node={node} />
                            {node.is_terminal && (
                              <span className="inline-flex items-center gap-1 rounded border border-sky-500/50 bg-sky-500/20 px-1.5 py-0.5 text-[10px] font-semibold text-sky-700 dark:text-sky-300">
                                <Flag className="h-3 w-3" />
                                <span>终局节点</span>
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="mt-1.5 font-medium text-[var(--text-primary)]">
                          {node.question}
                        </div>

                        {node.reason && (
                          <p className="mt-1 leading-relaxed text-[var(--text-secondary)]">
                            {node.reason}
                          </p>
                        )}

                        {node.overridden_by_ai && (
                          <div className="mt-2 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 text-[11px] text-amber-800 dark:text-amber-300">
                            <div>
                              <strong>程序原判定：</strong>
                              {node.program_answer ?? '—'}
                              {node.program_branch ? ` (${node.program_branch})` : ''}
                            </div>
                            {node.override_reason && (
                              <div className="mt-0.5">
                                <strong>覆写理由：</strong>
                                {node.override_reason}
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </section>
            );
          })}
        </div>
      ) : (
        <div className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-3 text-center text-xs text-[var(--text-muted)]">
          {onlyHighlights
            ? '当前链路无程序/覆写/终局节点匹配筛选条件。'
            : '单阶段极速模式不生成完整 §1–§14 节点轨迹，请切换「两阶段精析」查看完整链路。'}
        </div>
      )}

      {/* Terminal outcome banner */}
      {trace.terminal && (
        <div
          className={`flex items-start justify-between gap-2 rounded-lg border px-3 py-2.5 text-xs ${terminalToneClass(
            trace.terminal.outcome,
          )}`}
        >
          <div className="flex items-start gap-2">
            <Flag className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <div className="font-semibold">
                终局结论 · §{trace.terminal.node_id} · {trace.terminal.outcome_label}
              </div>
              {trace.terminal.label && (
                <div className="mt-0.5 text-[11px] opacity-90">{trace.terminal.label}</div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
