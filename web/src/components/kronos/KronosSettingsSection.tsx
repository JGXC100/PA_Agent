import {
  AlertCircle,
  CheckCircle2,
  Download,
  Loader2,
  RefreshCw,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';

import { ApiError } from '../../api/client';
import {
  KRONOS_HF_MIRROR_URL,
  KRONOS_INSTALL_COMMAND,
  getKronosStatus,
  preloadKronosModel,
  unloadKronosModel,
  type KronosDevice,
  type KronosModelSize,
  type KronosPreloadResult,
  type KronosStatusSnapshot,
  type KronosUnloadResult,
} from '../../api/kronos';

export interface KronosSettingsDraft {
  model_size: KronosModelSize;
  device: KronosDevice;
  lookback: number;
  pred_len: number;
  sample_count: number;
  temperature: number;
  top_p: number;
  inject_into_analysis: boolean;
  hf_endpoint: string;
  local_model_dir: string;
}

export interface KronosSettingsSectionProps {
  canLoad: boolean;
  refreshNonce?: number;
  value: KronosSettingsDraft;
  onChange: <K extends keyof KronosSettingsDraft>(key: K, val: KronosSettingsDraft[K]) => void;
}

const KRONOS_MODELS: readonly {
  value: KronosModelSize;
  title: string;
  maxContext: number;
  hint: string;
}[] = [
  {
    value: 'mini',
    title: 'Kronos-mini',
    maxContext: 2048,
    hint: '轻量最快 · 支持最长 2048 根历史 K 线',
  },
  {
    value: 'small',
    title: 'Kronos-small（默认）',
    maxContext: 512,
    hint: '均衡推荐 · 精度与速度兼顾（512 上下文）',
  },
  {
    value: 'base',
    title: 'Kronos-base',
    maxContext: 512,
    hint: '高精度大容量 · 建议 CUDA / MPS 加速',
  },
];

const KRONOS_DEVICES: readonly { value: KronosDevice; label: string }[] = [
  { value: 'auto', label: '自动（CUDA→MPS→CPU）' },
  { value: 'cuda', label: 'CUDA GPU' },
  { value: 'mps', label: 'Apple MPS' },
  { value: 'cpu', label: 'CPU' },
];

function describeError(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    return err.message || fallback;
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return fallback;
}

export function KronosSettingsSection({
  canLoad,
  refreshNonce = 0,
  value,
  onChange,
}: KronosSettingsSectionProps) {
  const [kronosStatus, setKronosStatus] = useState<KronosStatusSnapshot | null>(null);
  const [loadingKronosStatus, setLoadingKronosStatus] = useState<boolean>(false);
  const [kronosStatusError, setKronosStatusError] = useState<string | null>(null);
  const [preloadingKronos, setPreloadingKronos] = useState<boolean>(false);
  const [unloadingKronos, setUnloadingKronos] = useState<boolean>(false);
  const [kronosActionResult, setKronosActionResult] = useState<
    KronosPreloadResult | KronosUnloadResult | null
  >(null);
  const [kronosActionError, setKronosActionError] = useState<string | null>(null);

  const fetchKronosStatus = useCallback(async (signal?: AbortSignal) => {
    setLoadingKronosStatus(true);
    setKronosStatusError(null);
    try {
      const status = await getKronosStatus(signal);
      setKronosStatus(status);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setKronosStatusError(describeError(err, '检测 Kronos 运行环境失败。'));
    } finally {
      setLoadingKronosStatus(false);
    }
  }, []);

  useEffect(() => {
    if (!canLoad) return;
    const ctrl = new AbortController();
    void fetchKronosStatus(ctrl.signal);
    return () => ctrl.abort();
  }, [canLoad, refreshNonce, fetchKronosStatus]);

  const handlePreloadKronos = async () => {
    setPreloadingKronos(true);
    setKronosActionResult(null);
    setKronosActionError(null);
    try {
      const res = await preloadKronosModel({
        model_size: value.model_size,
        device: value.device,
        hf_endpoint: value.hf_endpoint.trim(),
        local_model_dir: value.local_model_dir.trim(),
      });
      setKronosActionResult(res);
      await fetchKronosStatus();
    } catch (err) {
      setKronosActionError(describeError(err, '预加载 Kronos 模型失败，请检查依赖或镜像配置。'));
      await fetchKronosStatus();
    } finally {
      setPreloadingKronos(false);
    }
  };

  const handleUnloadKronos = async () => {
    setUnloadingKronos(true);
    setKronosActionResult(null);
    setKronosActionError(null);
    try {
      const res = await unloadKronosModel();
      setKronosActionResult(res);
      await fetchKronosStatus();
    } catch (err) {
      setKronosActionError(describeError(err, '释放 Kronos 模型内存失败。'));
    } finally {
      setUnloadingKronos(false);
    }
  };

  return (
    <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-violet-500/15 text-violet-600 dark:text-violet-400">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">
              Kronos K 线预测（本地时间序列基础模型）
            </h2>
            <p className="text-[11px] text-[var(--text-muted)]">
              可选本地 PyTorch 推理引擎 · 支持概率多路径预测叠加与 Stage 2 软参考注入
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={loadingKronosStatus}
            onClick={() => void fetchKronosStatus()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loadingKronosStatus ? 'animate-spin' : ''}`} />
            <span>刷新状态</span>
          </button>

          <button
            type="button"
            disabled={preloadingKronos || unloadingKronos}
            onClick={() => void handlePreloadKronos()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-violet-500/40 bg-violet-500/10 px-3 py-1.5 text-xs font-medium text-violet-600 transition hover:bg-violet-500/20 disabled:opacity-50 dark:text-violet-300"
          >
            {preloadingKronos ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            <span>{preloadingKronos ? '正在加载模型…' : '检测 / 预加载模型'}</span>
          </button>

          <button
            type="button"
            disabled={unloadingKronos || preloadingKronos}
            onClick={() => void handleUnloadKronos()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:border-red-500/40 hover:text-red-600 disabled:opacity-50 dark:hover:text-red-400"
          >
            {unloadingKronos ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Trash2 className="h-3.5 w-3.5" />
            )}
            <span>释放模型内存</span>
          </button>
        </div>
      </div>

      {/* Live readiness status card */}
      <div className="mt-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-3.5">
        {kronosStatus ? (
          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={[
                    'inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium',
                    kronosStatus.available
                      ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400'
                      : 'border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300',
                  ].join(' ')}
                >
                  {kronosStatus.available ? (
                    <CheckCircle2 className="h-3 w-3" />
                  ) : (
                    <AlertCircle className="h-3 w-3" />
                  )}
                  <span>{kronosStatus.available ? '依赖已就绪' : '未安装可选依赖'}</span>
                </span>

                <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                  设备: {kronosStatus.resolved_device}
                </span>

                <span
                  className={[
                    'rounded-full border px-2 py-0.5 text-[11px] font-medium',
                    kronosStatus.loaded
                      ? 'border-sky-500/35 bg-sky-500/10 text-sky-600 dark:text-sky-300'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-muted)]',
                  ].join(' ')}
                >
                  {kronosStatus.loaded
                    ? `已加载: Kronos-${kronosStatus.loaded_model_size} @ ${kronosStatus.loaded_device}`
                    : '模型未驻留内存'}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
                <span>CUDA: {kronosStatus.cuda_available ? '可用' : '无'}</span>
                <span>·</span>
                <span>MPS: {kronosStatus.mps_available ? '可用' : '无'}</span>
              </div>
            </div>

            <div className="text-[11px] text-[var(--text-muted)] break-all">
              权重来源：<code className="font-mono">{kronosStatus.effective_weight_source}</code>
            </div>

            {kronosStatus.device_error && (
              <div className="flex items-start gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-2 text-xs text-amber-700 dark:text-amber-300">
                <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{kronosStatus.device_error}</span>
              </div>
            )}

            {!kronosStatus.available && (
              <div className="space-y-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2.5 text-xs text-amber-800 dark:text-amber-200">
                <div className="font-medium">
                  缺少可选 ML 依赖：{kronosStatus.missing_packages.join(', ')}
                </div>
                <p className="text-[11px] opacity-90">
                  主程序与纯 PA 分析不受影响；如需启用本地 Kronos K 线预测，请在后端虚拟环境中执行：
                </p>
                <pre className="overflow-x-auto rounded border border-amber-500/30 bg-[var(--bg-panel)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--text-primary)]">
                  {kronosStatus.install_hint || KRONOS_INSTALL_COMMAND}
                </pre>
              </div>
            )}
          </div>
        ) : kronosStatusError ? (
          <div className="flex items-center gap-2 text-xs text-red-600 dark:text-red-400">
            <AlertCircle className="h-3.5 w-3.5 shrink-0" />
            <span>{kronosStatusError}</span>
          </div>
        ) : (
          <div className="flex items-center gap-2 text-xs text-[var(--text-muted)]">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-violet-500" />
            <span>正在检测 Kronos 运行环境…</span>
          </div>
        )}
      </div>

      {/* Model size selector */}
      <div className="mt-4 space-y-2">
        <div className="text-xs font-medium text-[var(--text-secondary)]">默认模型规格</div>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          {KRONOS_MODELS.map((m) => {
            const active = value.model_size === m.value;
            return (
              <button
                key={m.value}
                type="button"
                onClick={() => onChange('model_size', m.value)}
                className={[
                  'rounded-lg border p-3 text-left transition',
                  active
                    ? 'border-violet-500 bg-violet-500/15 text-violet-600 dark:text-violet-300'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 text-[var(--text-secondary)] hover:border-violet-500/40',
                ].join(' ')}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold">{m.title}</span>
                  <span className="rounded bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                    ≤{m.maxContext}
                  </span>
                </div>
                <div className="mt-1 text-[11px] text-[var(--text-muted)]">{m.hint}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Compute device + analysis injection toggle */}
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="space-y-1.5">
          <div className="text-xs font-medium text-[var(--text-secondary)]">计算设备</div>
          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">
            {KRONOS_DEVICES.map((dev) => {
              const active = value.device === dev.value;
              return (
                <button
                  key={dev.value}
                  type="button"
                  onClick={() => onChange('device', dev.value)}
                  className={[
                    'rounded-lg border px-2.5 py-2 text-center text-[11px] font-medium transition',
                    active
                      ? 'border-violet-500 bg-violet-500/15 text-violet-600 dark:text-violet-300'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  {dev.label}
                </button>
              );
            })}
          </div>
        </div>

        <label className="flex cursor-pointer items-start justify-between gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 px-3 py-2.5">
          <span className="min-w-0">
            <span className="block text-xs font-medium text-[var(--text-primary)]">
              默认在 AI 分析时注入 Kronos 软参考
            </span>
            <span className="mt-0.5 block text-[11px] text-[var(--text-muted)]">
              仅注入 Stage 2 交易决策与快速扫描，Stage 1 保持 100% 纯 PA
            </span>
          </span>
          <button
            type="button"
            role="switch"
            aria-checked={value.inject_into_analysis}
            onClick={() => onChange('inject_into_analysis', !value.inject_into_analysis)}
            className={[
              'relative mt-0.5 inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors',
              value.inject_into_analysis ? 'bg-sky-600' : 'bg-[var(--border-subtle)]',
            ].join(' ')}
          >
            <span
              className={[
                'inline-block h-3.5 w-3.5 rounded-full bg-white shadow transition-transform',
                value.inject_into_analysis ? 'translate-x-4.5' : 'translate-x-1',
              ].join(' ')}
            />
          </button>
        </label>
      </div>

      {/* Numeric sampling parameters */}
      <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        <div className="space-y-1">
          <label
            htmlFor="kronos-lookback"
            className="text-xs font-medium text-[var(--text-secondary)]"
          >
            历史回看 (Lookback)
          </label>
          <input
            id="kronos-lookback"
            type="number"
            min={10}
            max={2048}
            value={value.lookback}
            onChange={(e) => {
              const parsed = Number.parseInt(e.target.value, 10);
              if (!Number.isNaN(parsed)) onChange('lookback', parsed);
            }}
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-violet-500 focus:outline-none"
          />
          <p className="text-[10px] text-[var(--text-muted)]">10–2048（自动按模型上限截断）</p>
        </div>

        <div className="space-y-1">
          <label
            htmlFor="kronos-pred-len"
            className="text-xs font-medium text-[var(--text-secondary)]"
          >
            默认预测步数
          </label>
          <input
            id="kronos-pred-len"
            type="number"
            min={1}
            max={120}
            value={value.pred_len}
            onChange={(e) => {
              const parsed = Number.parseInt(e.target.value, 10);
              if (!Number.isNaN(parsed)) onChange('pred_len', parsed);
            }}
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-violet-500 focus:outline-none"
          />
          <p className="text-[10px] text-[var(--text-muted)]">1–120 根未来 K 线</p>
        </div>

        <div className="space-y-1">
          <label
            htmlFor="kronos-sample-count"
            className="text-xs font-medium text-[var(--text-secondary)]"
          >
            采样路径数
          </label>
          <input
            id="kronos-sample-count"
            type="number"
            min={1}
            max={30}
            value={value.sample_count}
            onChange={(e) => {
              const parsed = Number.parseInt(e.target.value, 10);
              if (!Number.isNaN(parsed)) onChange('sample_count', parsed);
            }}
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-violet-500 focus:outline-none"
          />
          <p className="text-[10px] text-[var(--text-muted)]">1–30（默认 10 路径）</p>
        </div>

        <div className="space-y-1">
          <label
            htmlFor="kronos-temperature"
            className="text-xs font-medium text-[var(--text-secondary)]"
          >
            采样温度 (T)
          </label>
          <input
            id="kronos-temperature"
            type="number"
            min={0.1}
            max={5.0}
            step={0.1}
            value={value.temperature}
            onChange={(e) => {
              const parsed = Number.parseFloat(e.target.value);
              if (!Number.isNaN(parsed)) onChange('temperature', parsed);
            }}
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-violet-500 focus:outline-none"
          />
          <p className="text-[10px] text-[var(--text-muted)]">0.1–5.0（默认 1.0）</p>
        </div>

        <div className="space-y-1">
          <label
            htmlFor="kronos-top-p"
            className="text-xs font-medium text-[var(--text-secondary)]"
          >
            核采样 (top_p)
          </label>
          <input
            id="kronos-top-p"
            type="number"
            min={0.1}
            max={1.0}
            step={0.05}
            value={value.top_p}
            onChange={(e) => {
              const parsed = Number.parseFloat(e.target.value);
              if (!Number.isNaN(parsed)) onChange('top_p', parsed);
            }}
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-violet-500 focus:outline-none"
          />
          <p className="text-[10px] text-[var(--text-muted)]">0.1–1.0（默认 0.9）</p>
        </div>
      </div>

      {/* Mirror endpoint & offline directory */}
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label
              htmlFor="kronos-hf-endpoint"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              Hugging Face 镜像地址（可选）
            </label>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onChange('hf_endpoint', KRONOS_HF_MIRROR_URL)}
                className="rounded border border-violet-500/40 bg-violet-500/10 px-2 py-0.5 text-[10px] font-medium text-violet-600 transition hover:bg-violet-500/20 dark:text-violet-300"
              >
                一键填入 {KRONOS_HF_MIRROR_URL}
              </button>
              {value.hf_endpoint ? (
                <button
                  type="button"
                  onClick={() => onChange('hf_endpoint', '')}
                  className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                >
                  恢复官方
                </button>
              ) : null}
            </div>
          </div>
          <input
            id="kronos-hf-endpoint"
            type="url"
            value={value.hf_endpoint}
            onChange={(e) => onChange('hf_endpoint', e.target.value)}
            placeholder="留空使用环境变量 HF_ENDPOINT 或官方源"
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] placeholder:font-sans placeholder:text-[var(--text-muted)] focus:border-violet-500 focus:outline-none"
          />
          <p className="text-[11px] text-[var(--text-muted)]">
            国内网络推荐点击一键填入 <code className="font-mono">{KRONOS_HF_MIRROR_URL}</code>
          </p>
        </div>

        <div className="space-y-1.5">
          <label
            htmlFor="kronos-local-model-dir"
            className="text-xs font-medium text-[var(--text-secondary)]"
          >
            本地离线模型目录（可选 · 优先级最高）
          </label>
          <input
            id="kronos-local-model-dir"
            type="text"
            value={value.local_model_dir}
            onChange={(e) => onChange('local_model_dir', e.target.value)}
            placeholder="例如 /opt/models/kronos（含 Kronos-small 与 Kronos-Tokenizer-base）"
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] placeholder:font-sans placeholder:text-[var(--text-muted)] focus:border-violet-500 focus:outline-none"
          />
          <p className="text-[11px] text-[var(--text-muted)]">
            配置后完全跳过网络下载，适用于内网或离线部署环境
          </p>
        </div>
      </div>

      {/* Inline preload / unload feedback */}
      {kronosActionResult && (
        <div className="mt-3 flex items-start gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
          <div className="min-w-0 space-y-0.5">
            <div className="font-medium">{kronosActionResult.message}</div>
            {'load_time_ms' in kronosActionResult ? (
              <div className="text-[11px] opacity-85 tabular-nums">
                模型: Kronos-{kronosActionResult.model_size} · 设备:{' '}
                {kronosActionResult.resolved_device} · 来源: {kronosActionResult.weight_source} ·
                耗时: {kronosActionResult.load_time_ms}ms
              </div>
            ) : null}
          </div>
        </div>
      )}
      {kronosActionError && (
        <div className="mt-3 flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-600 dark:text-red-400">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span className="min-w-0 break-words whitespace-pre-line">{kronosActionError}</span>
        </div>
      )}
    </section>
  );
}
