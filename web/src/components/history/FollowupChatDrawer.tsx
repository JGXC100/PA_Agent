import {
  AlertCircle,
  Brain,
  ChevronDown,
  ChevronRight,
  Loader2,
  MessageSquare,
  Send,
  Sparkles,
  Square,
  X,
} from 'lucide-react';
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
} from 'react';

import { ApiError } from '../../api/client';
import {
  cancelRecordFollowup,
  startRecordFollowup,
  streamRecordFollowup,
  type FollowupTurnItem,
} from '../../api/records';
import type { SSEEventFrame } from '../../api/types';

export interface FollowupChatDrawerProps {
  recordId: string;
  symbol: string;
  timeframe: string;
  turns: FollowupTurnItem[];
  onTurnsChange: (nextTurns: FollowupTurnItem[]) => void;
  onClose?: () => void;
}

const ACTIVE_FOLLOWUP_STORAGE_KEY = 'pa_web_active_followup_job';

const QUICK_PROMPTS = [
  '如果当前已持仓，应该如何设置移动止损与分批止盈？',
  '请解释本次决策最核心的价位依据与结构失效条件。',
  '复盘 K1 棒型和当前市场周期是否匹配？',
] as const;

interface StoredFollowupJob {
  recordId: string;
  jobId: string;
  userMessage: string;
}

function readStoredFollowupJob(recordId: string): StoredFollowupJob | null {
  try {
    const raw = window.sessionStorage.getItem(ACTIVE_FOLLOWUP_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<StoredFollowupJob>;
    if (
      parsed &&
      parsed.recordId === recordId &&
      typeof parsed.jobId === 'string' &&
      parsed.jobId
    ) {
      return {
        recordId: parsed.recordId,
        jobId: parsed.jobId,
        userMessage: typeof parsed.userMessage === 'string' ? parsed.userMessage : '',
      };
    }
  } catch {
    // Ignore storage errors
  }
  return null;
}

function writeStoredFollowupJob(job: StoredFollowupJob | null): void {
  try {
    if (!job) {
      window.sessionStorage.removeItem(ACTIVE_FOLLOWUP_STORAGE_KEY);
    } else {
      window.sessionStorage.setItem(ACTIVE_FOLLOWUP_STORAGE_KEY, JSON.stringify(job));
    }
  } catch {
    // Ignore storage errors
  }
}

function formatTurnTime(tsMs: number): string {
  if (!Number.isFinite(tsMs) || tsMs <= 0) return '';
  const dt = new Date(tsMs);
  const mm = String(dt.getMonth() + 1).padStart(2, '0');
  const dd = String(dt.getDate()).padStart(2, '0');
  const hh = String(dt.getHours()).padStart(2, '0');
  const min = String(dt.getMinutes()).padStart(2, '0');
  return `${mm}-${dd} ${hh}:${min}`;
}

function asFollowupTurn(raw: unknown): FollowupTurnItem | null {
  if (!raw || typeof raw !== 'object') return null;
  const obj = raw as Record<string, unknown>;
  if (typeof obj.turn !== 'number') return null;
  return {
    turn: obj.turn,
    ts_ms: typeof obj.ts_ms === 'number' ? obj.ts_ms : Date.now(),
    user: typeof obj.user === 'string' ? obj.user : '',
    ai_content: typeof obj.ai_content === 'string' ? obj.ai_content : '',
    ai_reasoning: typeof obj.ai_reasoning === 'string' ? obj.ai_reasoning : null,
    usage: obj.usage && typeof obj.usage === 'object' ? (obj.usage as FollowupTurnItem['usage']) : {},
    cancelled: Boolean(obj.cancelled),
  };
}

function mergeTurn(existing: FollowupTurnItem[], incoming: FollowupTurnItem): FollowupTurnItem[] {
  const idx = existing.findIndex((t) => t.turn === incoming.turn);
  if (idx >= 0) {
    const copy = existing.slice();
    copy[idx] = incoming;
    return copy;
  }
  return [...existing, incoming];
}

export function FollowupChatDrawer({
  recordId,
  symbol,
  timeframe,
  turns,
  onTurnsChange,
  onClose,
}: FollowupChatDrawerProps) {
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [pendingUserMessage, setPendingUserMessage] = useState<string>('');
  const [streamReasoning, setStreamReasoning] = useState<string>('');
  const [streamContent, setStreamContent] = useState<string>('');
  const [showLiveReasoning, setShowLiveReasoning] = useState<boolean>(true);
  const [expandedReasoningTurns, setExpandedReasoningTurns] = useState<Record<number, boolean>>({});
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const turnsRef = useRef<FollowupTurnItem[]>(turns);
  const onTurnsChangeRef = useRef(onTurnsChange);
  const bottomAnchorRef = useRef<HTMLDivElement | null>(null);

  turnsRef.current = turns;
  onTurnsChangeRef.current = onTurnsChange;

  const stopStreamListener = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
  }, []);

  const subscribeToFollowupJob = useCallback(
    async (
      targetRecordId: string,
      jobId: string,
      userMessage: string,
      options?: { isReconnect?: boolean },
    ) => {
      stopStreamListener();
      const controller = new AbortController();
      abortRef.current = controller;

      setIsStreaming(true);
      setIsCancelling(false);
      setActiveJobId(jobId);
      setPendingUserMessage(userMessage);
      setStreamReasoning('');
      setStreamContent('');
      setErrorMsg(null);
      setNoticeMsg(null);
      setShowLiveReasoning(true);

      let completedNormally = false;

      const handleEvent = (frame: SSEEventFrame) => {
        const data = frame.data;
        if (frame.event === 'reasoning_delta') {
          const delta = typeof data.delta === 'string' ? data.delta : '';
          if (delta) {
            setStreamReasoning((prev) => prev + delta);
          }
        } else if (frame.event === 'content_delta') {
          const delta = typeof data.delta === 'string' ? data.delta : '';
          if (delta) {
            setStreamContent((prev) => prev + delta);
          }
        } else if (frame.event === 'done') {
          completedNormally = true;
          const persisted = asFollowupTurn(data.turn);
          if (persisted) {
            const nextTurns = mergeTurn(turnsRef.current, persisted);
            turnsRef.current = nextTurns;
            onTurnsChangeRef.current(nextTurns);
          }
          writeStoredFollowupJob(null);
          setIsStreaming(false);
          setIsCancelling(false);
          setActiveJobId(null);
          setPendingUserMessage('');
          setStreamReasoning('');
          setStreamContent('');
        } else if (frame.event === 'error') {
          completedNormally = true;
          const isCancelled = Boolean(data.cancelled) || data.code === 'cancelled';
          const persisted = asFollowupTurn(data.turn);
          if (persisted) {
            const nextTurns = mergeTurn(turnsRef.current, persisted);
            turnsRef.current = nextTurns;
            onTurnsChangeRef.current(nextTurns);
          }
          const msg =
            typeof data.message === 'string' && data.message
              ? data.message
              : isCancelled
                ? '追问已取消'
                : '追问执行失败';
          if (isCancelled) {
            setNoticeMsg(msg);
          } else {
            setErrorMsg(msg);
          }
          writeStoredFollowupJob(null);
          setIsStreaming(false);
          setIsCancelling(false);
          setActiveJobId(null);
          setPendingUserMessage('');
          setStreamReasoning('');
          setStreamContent('');
        }
      };

      try {
        await streamRecordFollowup(targetRecordId, jobId, {
          onEvent: handleEvent,
          signal: controller.signal,
        });
      } catch (err) {
        if (controller.signal.aborted) {
          return;
        }
        writeStoredFollowupJob(null);
        if (options?.isReconnect && err instanceof ApiError && err.status === 404) {
          return;
        }
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '追问流式连接中断';
        setErrorMsg(msg);
      } finally {
        if (!controller.signal.aborted && !completedNormally) {
          setIsStreaming(false);
          setIsCancelling(false);
          setActiveJobId(null);
          setPendingUserMessage('');
          writeStoredFollowupJob(null);
        }
      }
    },
    [stopStreamListener],
  );

  // Reset UI & optionally reconnect active in-flight stream whenever recordId changes
  useEffect(() => {
    stopStreamListener();
    setIsStreaming(false);
    setIsCancelling(false);
    setActiveJobId(null);
    setPendingUserMessage('');
    setStreamReasoning('');
    setStreamContent('');
    setErrorMsg(null);
    setNoticeMsg(null);
    setExpandedReasoningTurns({});

    const stored = readStoredFollowupJob(recordId);
    if (stored) {
      void subscribeToFollowupJob(recordId, stored.jobId, stored.userMessage, {
        isReconnect: true,
      });
    }

    return () => {
      stopStreamListener();
    };
  }, [recordId, stopStreamListener, subscribeToFollowupJob]);

  // Smooth auto-scroll on incoming tokens or turns
  useEffect(() => {
    bottomAnchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns.length, streamReasoning, streamContent, isStreaming]);

  const sendMessage = useCallback(
    async (rawText: string) => {
      const trimmed = rawText.trim();
      if (!trimmed || isStreaming) return;

      setInput('');
      setErrorMsg(null);
      setNoticeMsg(null);

      try {
        const created = await startRecordFollowup(recordId, trimmed);
        writeStoredFollowupJob({
          recordId,
          jobId: created.job_id,
          userMessage: trimmed,
        });
        await subscribeToFollowupJob(recordId, created.job_id, trimmed);
      } catch (err) {
        const msg =
          err instanceof ApiError
            ? err.message
            : err instanceof Error
              ? err.message
              : '发起追问失败';
        setErrorMsg(msg);
        setInput(trimmed);
      }
    },
    [isStreaming, recordId, subscribeToFollowupJob],
  );

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void sendMessage(input);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void sendMessage(input);
    }
  };

  const handleCancel = async () => {
    if (!activeJobId || isCancelling) return;
    setIsCancelling(true);
    try {
      await cancelRecordFollowup(recordId, activeJobId);
    } catch (err) {
      const msg = err instanceof Error ? err.message : '取消追问请求失败';
      setErrorMsg(msg);
      setIsCancelling(false);
    }
  };

  const toggleTurnReasoning = (turnNum: number) => {
    setExpandedReasoningTurns((prev) => ({
      ...prev,
      [turnNum]: !prev[turnNum],
    }));
  };

  return (
    <div className="flex h-full flex-col rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)]">
      {/* Header */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-3.5 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-sky-500/15 text-sky-500">
            <MessageSquare className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <div className="flex min-w-0 items-center gap-1.5 text-xs font-semibold text-[var(--text-primary)]">
              <span className="truncate">追问助手 · FreeChatSession</span>
              <span className="shrink-0 rounded bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-muted)] tabular-nums">
                {turns.length} 轮
              </span>
            </div>
            <div className="truncate text-[11px] text-[var(--text-muted)]">
              锚定 {symbol} ({timeframe}) · 自动同步至 .followups.jsonl
            </div>
          </div>
        </div>

        {onClose && (
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-[var(--text-muted)] transition hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]"
            aria-label="关闭追问抽屉"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Messages area */}
      <div className="flex-1 space-y-3 overflow-y-auto p-3.5">
        {turns.length === 0 && !isStreaming && (
          <div className="space-y-3 py-4 text-center">
            <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/10 text-sky-500">
              <Sparkles className="h-5 w-5" />
            </div>
            <div className="space-y-1">
              <p className="text-xs font-semibold text-[var(--text-primary)]">
                基于本次历史分析记录继续自由追问
              </p>
              <p className="mx-auto max-w-sm text-[11px] leading-relaxed text-[var(--text-muted)]">
                支持持仓管理、止损/止盈细化、K1 棒型核对与结构复盘；每轮对话自动持久化，刷新页面或切换桌面端均完整保留。
              </p>
            </div>
            <div className="flex flex-wrap justify-center gap-1.5 pt-1">
              {QUICK_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => void sendMessage(prompt)}
                  className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-left text-[11px] text-[var(--text-secondary)] transition hover:border-sky-500/45 hover:text-[var(--text-primary)]"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Persisted turns */}
        {turns.map((turn) => {
          const reasoningOpen = Boolean(expandedReasoningTurns[turn.turn]);
          const totalTokens = Number(turn.usage?.total_tokens ?? 0);
          const promptTokens = Number(turn.usage?.prompt_tokens ?? 0);
          const cachedTokens = Number(turn.usage?.cached_prompt_tokens ?? 0);
          const cachePct =
            promptTokens > 0 ? Math.round((cachedTokens / promptTokens) * 1000) / 10 : null;

          return (
            <div key={`${recordId}:turn:${turn.turn}`} className="space-y-2">
              {/* User message */}
              <div className="flex justify-end">
                <div className="max-w-[88%] rounded-2xl rounded-tr-sm bg-sky-600 px-3 py-2 text-xs leading-relaxed text-white shadow-xs">
                  <div className="mb-1 flex items-center justify-between gap-3 text-[10px] text-sky-100/80">
                    <span>第 {turn.turn} 轮追问</span>
                    <span className="tabular-nums">{formatTurnTime(turn.ts_ms)}</span>
                  </div>
                  <div className="break-words whitespace-pre-wrap">{turn.user}</div>
                </div>
              </div>

              {/* Assistant response */}
              <div className="flex justify-start">
                <div className="w-full max-w-[94%] space-y-2 rounded-2xl rounded-tl-sm border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2.5 text-xs">
                  {turn.cancelled ? (
                    <div className="flex items-center gap-1.5 text-[11px] text-amber-500 dark:text-amber-400">
                      <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                      <span>本轮追问已中途取消</span>
                    </div>
                  ) : (
                    <>
                      {turn.ai_reasoning && (
                        <div className="overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-panel)]">
                          <button
                            type="button"
                            onClick={() => toggleTurnReasoning(turn.turn)}
                            className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[11px] text-[var(--text-secondary)] transition hover:text-[var(--text-primary)]"
                          >
                            <span className="inline-flex items-center gap-1.5 font-medium">
                              <Brain className="h-3.5 w-3.5 text-violet-400" />
                              <span>思考过程（{turn.ai_reasoning.length} 字）</span>
                            </span>
                            {reasoningOpen ? (
                              <ChevronDown className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                            ) : (
                              <ChevronRight className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                            )}
                          </button>
                          {reasoningOpen && (
                            <div className="max-h-56 overflow-y-auto border-t border-[var(--border-subtle)] px-2.5 py-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-[var(--text-muted)]">
                              {turn.ai_reasoning}
                            </div>
                          )}
                        </div>
                      )}

                      <div className="break-words leading-relaxed whitespace-pre-wrap text-[var(--text-primary)]">
                        {turn.ai_content || '（空回复）'}
                      </div>

                      {totalTokens > 0 && (
                        <div className="flex flex-wrap items-center gap-2 pt-0.5 text-[10px] text-[var(--text-muted)] tabular-nums">
                          <span>Tokens: {totalTokens.toLocaleString()}</span>
                          {cachePct !== null && (
                            <span className="rounded bg-[var(--bg-panel)] px-1.5 py-0.5 text-emerald-500 dark:text-emerald-400">
                              缓存命中 {cachePct}%
                            </span>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>
          );
        })}

        {/* Live streaming turn */}
        {isStreaming && (
          <div className="space-y-2">
            {pendingUserMessage && (
              <div className="flex justify-end">
                <div className="max-w-[88%] rounded-2xl rounded-tr-sm bg-sky-600 px-3 py-2 text-xs leading-relaxed text-white shadow-xs">
                  <div className="mb-1 text-[10px] text-sky-100/80">正在追问…</div>
                  <div className="break-words whitespace-pre-wrap">{pendingUserMessage}</div>
                </div>
              </div>
            )}

            <div className="flex justify-start">
              <div className="w-full max-w-[94%] space-y-2 rounded-2xl rounded-tl-sm border border-sky-500/45 bg-[var(--bg-elevated)] px-3 py-2.5 text-xs">
                <div className="flex items-center justify-between gap-2 text-[11px] text-sky-500 dark:text-sky-400">
                  <span className="inline-flex items-center gap-1.5 font-medium">
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    <span>{streamContent ? '正在流式输出回复…' : 'AI 正在结合历史分析思考…'}</span>
                  </span>
                </div>

                {streamReasoning && (
                  <div className="overflow-hidden rounded-lg border border-violet-500/30 bg-[var(--bg-panel)]">
                    <button
                      type="button"
                      onClick={() => setShowLiveReasoning((v) => !v)}
                      className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[11px] text-violet-700 dark:text-violet-400"
                    >
                      <span className="inline-flex items-center gap-1.5 font-medium">
                        <Brain className="h-3.5 w-3.5" />
                        <span>实时推理流</span>
                      </span>
                      {showLiveReasoning ? (
                        <ChevronDown className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5" />
                      )}
                    </button>
                    {showLiveReasoning && (
                      <div className="max-h-48 overflow-y-auto border-t border-[var(--border-subtle)] px-2.5 py-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap text-[var(--text-muted)]">
                        {streamReasoning}
                      </div>
                    )}
                  </div>
                )}

                {streamContent && (
                  <div className="break-words leading-relaxed whitespace-pre-wrap text-[var(--text-primary)]">
                    {streamContent}
                    <span className="ml-0.5 inline-block h-3.5 w-1.5 animate-pulse rounded-xs bg-sky-500 align-middle" />
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {noticeMsg && (
          <div className="flex items-center gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-500 dark:text-amber-400">
            <AlertCircle className="h-3.5 w-3.5 shrink-0" />
            <span>{noticeMsg}</span>
          </div>
        )}

        {errorMsg && (
          <div className="flex items-start gap-1.5 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span className="min-w-0 break-words">{errorMsg}</span>
          </div>
        )}

        <div ref={bottomAnchorRef} />
      </div>

      {/* Input composer */}
      <form
        onSubmit={handleSubmit}
        className="border-t border-[var(--border-subtle)] bg-[var(--bg-panel)] p-3"
      >
        <div className="flex items-end gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isStreaming}
            rows={2}
            placeholder="输入追问内容（Enter 发送，Shift+Enter 换行）…"
            className="min-h-[44px] max-h-28 flex-1 resize-none rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-sky-500 focus:outline-none disabled:opacity-60"
          />

          {isStreaming ? (
            <button
              type="button"
              disabled={isCancelling}
              onClick={() => void handleCancel()}
              className="inline-flex h-[44px] shrink-0 items-center gap-1.5 rounded-lg bg-red-600 px-3 text-xs font-semibold text-white shadow-xs transition hover:bg-red-500 disabled:opacity-50"
            >
              {isCancelling ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Square className="h-3.5 w-3.5 fill-current" />
              )}
              <span>停止</span>
            </button>
          ) : (
            <button
              type="submit"
              disabled={!input.trim()}
              className="inline-flex h-[44px] shrink-0 items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 text-xs font-semibold text-white shadow-xs transition hover:bg-sky-500 disabled:cursor-not-allowed disabled:opacity-45"
            >
              <Send className="h-3.5 w-3.5" />
              <span>发送</span>
            </button>
          )}
        </div>
      </form>
    </div>
  );
}
