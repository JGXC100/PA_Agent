import {
  AlertCircle,
  Bell,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  PlugZap,
  RefreshCw,
  RotateCcw,
  Save,
  Send,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';

import { ApiError } from '../api/client';
import {
  KRONOS_HF_MIRROR_URL,
  KRONOS_INSTALL_COMMAND,
  getKronosStatus,
  preloadKronosModel,
  unloadKronosModel,
  type KronosPreloadResult,
  type KronosStatusSnapshot,
  type KronosUnloadResult,
} from '../api/kronos';
import {
  getSettings,
  testAIConnection,
  testNotifyChannel,
  updateSettings,
  type DecisionStance,
  type KlineAdjustMode,
  type KronosDevice,
  type KronosModelSize,
  type NormalizationMode,
  type ProviderPreset,
  type ReasoningEffort,
  type SettingsResponse,
  type SettingsUpdateRequest,
  type TestAIResponse,
  type TestNotifyResponse,
  type WebSettingsDataSourceKind,
} from '../api/settings';
import { useAuth } from '../stores/auth';
import { useSettings } from '../stores/settings';

interface SettingsFormState {
  // Provider
  model: string;
  base_url: string;
  api_key_input: string;
  clear_api_key: boolean;
  thinking: boolean;
  reasoning_effort: ReasoningEffort;
  context_window: number;

  // General & Trading
  decision_stance: DecisionStance;
  kline_adjust: KlineAdjustMode;
  analysis_bar_count: number;
  last_data_source: WebSettingsDataSourceKind;
  last_symbol: string;
  last_timeframe: string;
  last_tradingview_exchange: string;
  incremental_max_new_bars: number;
  decision_confidence_threshold: number;
  structure_flip_cooldown_bars: number;
  enable_next_bar_prediction: boolean;

  // Validation & Prompt
  normalization_mode: NormalizationMode;
  retry_enabled: boolean;
  retry_max: number;
  stage1_inject_pattern_briefs: boolean;

  // Tushare
  tushare_token_input: string;
  clear_tushare_token: boolean;

  // Feishu
  feishu_enabled: boolean;
  feishu_notify_on_order_only: boolean;
  feishu_webhook_input: string;
  clear_feishu_webhook: boolean;
  feishu_secret_input: string;
  clear_feishu_secret: boolean;
  feishu_app_id: string;
  feishu_app_secret_input: string;
  clear_feishu_app_secret: boolean;

  // PushPlus
  pushplus_enabled: boolean;
  pushplus_token_input: string;
  clear_pushplus_token: boolean;

  // Kronos
  kronos_model_size: KronosModelSize;
  kronos_device: KronosDevice;
  kronos_lookback: number;
  kronos_pred_len: number;
  kronos_sample_count: number;
  kronos_temperature: number;
  kronos_top_p: number;
  kronos_inject_into_analysis: boolean;
  kronos_hf_endpoint: string;
  kronos_local_model_dir: string;
}

const REASONING_EFFORTS: readonly { value: ReasoningEffort; label: string }[] = [
  { value: 'low', label: 'Low（快）' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
  { value: 'max', label: 'Max（深）' },
];

const DECISION_STANCES: readonly {
  value: DecisionStance;
  title: string;
  hint: string;
}[] = [
  { value: 'conservative', title: '保守', hint: '高确定性过滤，严格等待最优结构' },
  { value: 'balanced', title: '均衡（默认）', hint: '平衡胜率与出手频率，适合日常精析' },
  { value: 'aggressive', title: '激进', hint: '适度放宽次优形态门槛，捕捉更多机会' },
  { value: 'extreme_aggressive', title: '极度激进', hint: '无硬性禁止时强制给出方向与挂单方案' },
];

const KLINE_ADJUST_OPTIONS: readonly { value: KlineAdjustMode; label: string; hint: string }[] = [
  { value: 'qfq', label: '前复权 (qfq)', hint: '推荐 · 贴近当前价格' },
  { value: 'hfq', label: '后复权 (hfq)', hint: '历史连续收益视角' },
  { value: 'none', label: '不复权 (none)', hint: '原始除权价格' },
];

const DATA_SOURCE_OPTIONS: readonly { value: WebSettingsDataSourceKind; label: string }[] = [
  { value: 'ashare', label: 'A 股专属源（东财 / 腾讯 / Baostock）' },
  { value: 'tradingview', label: 'TradingView（黄金 / 加密 / 外盘）' },
  { value: 'akshare', label: 'AkShare（日线 / 小时线）' },
  { value: 'tushare', label: 'Tushare Pro' },
  { value: 'eastmoney_futures', label: '东方财富期货' },
];

const QUICK_BAR_COUNTS = [60, 100, 120, 200] as const;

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

function normalizeWebDataSource(src: string): WebSettingsDataSourceKind {
  switch (src) {
    case 'tradingview':
    case 'ashare':
    case 'akshare':
    case 'eastmoney_futures':
    case 'tushare':
      return src;
    default:
      return 'ashare';
  }
}

function formFromSettings(data: SettingsResponse): SettingsFormState {
  return {
    model: data.provider.model,
    base_url: data.provider.base_url,
    api_key_input: '',
    clear_api_key: false,
    thinking: data.provider.thinking,
    reasoning_effort: data.provider.reasoning_effort,
    context_window: data.provider.context_window,

    decision_stance: data.general.decision_stance,
    kline_adjust: data.general.kline_adjust,
    analysis_bar_count: data.general.analysis_bar_count,
    last_data_source: normalizeWebDataSource(data.general.last_data_source),
    last_symbol: data.general.last_symbol,
    last_timeframe: data.general.last_timeframe,
    last_tradingview_exchange: data.general.last_tradingview_exchange,
    incremental_max_new_bars: data.general.incremental_max_new_bars,
    decision_confidence_threshold: data.general.decision_confidence_threshold,
    structure_flip_cooldown_bars: data.general.structure_flip_cooldown_bars,
    enable_next_bar_prediction: data.general.enable_next_bar_prediction,

    normalization_mode: data.validation.normalization_mode,
    retry_enabled: data.validation.retry_enabled,
    retry_max: data.validation.retry_max,
    stage1_inject_pattern_briefs: data.prompt.stage1_inject_pattern_briefs,

    tushare_token_input: '',
    clear_tushare_token: false,

    feishu_enabled: data.feishu.enabled,
    feishu_notify_on_order_only: data.feishu.notify_on_order_only,
    feishu_webhook_input: '',
    clear_feishu_webhook: false,
    feishu_secret_input: '',
    clear_feishu_secret: false,
    feishu_app_id: data.feishu.app_id,
    feishu_app_secret_input: '',
    clear_feishu_app_secret: false,

    pushplus_enabled: data.pushplus.enabled,
    pushplus_token_input: '',
    clear_pushplus_token: false,

    kronos_model_size: data.kronos.model_size,
    kronos_device: data.kronos.device,
    kronos_lookback: data.kronos.lookback,
    kronos_pred_len: data.kronos.pred_len,
    kronos_sample_count: data.kronos.sample_count,
    kronos_temperature: data.kronos.temperature,
    kronos_top_p: data.kronos.top_p,
    kronos_inject_into_analysis: data.kronos.inject_into_analysis,
    kronos_hf_endpoint: data.kronos.hf_endpoint,
    kronos_local_model_dir: data.kronos.local_model_dir,
  };
}

function formsEqual(a: SettingsFormState, b: SettingsFormState): boolean {
  return (Object.keys(a) as Array<keyof SettingsFormState>).every((k) => a[k] === b[k]);
}

function formatTokenCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n % 1_000_000 === 0 ? 0 : 1)}M`;
  if (n >= 1_000) return `${Math.round(n / 1_000)}K`;
  return String(n);
}

function describeError(err: unknown, fallback: string): string {
  if (err instanceof ApiError) {
    return err.message || fallback;
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return fallback;
}

interface SecretInputProps {
  id: string;
  label: string;
  hasStored: boolean;
  maskedValue: string;
  value: string;
  cleared: boolean;
  placeholderEmpty: string;
  helperText?: string;
  extraBadge?: string;
  onChange: (value: string) => void;
  onToggleClear: () => void;
}

function SecretInput({
  id,
  label,
  hasStored,
  maskedValue,
  value,
  cleared,
  placeholderEmpty,
  helperText,
  extraBadge,
  onChange,
  onToggleClear,
}: SecretInputProps) {
  const [visible, setVisible] = useState(false);

  const placeholder = cleared
    ? '保存后将清除原有密钥（输入新值可取消清除）'
    : hasStored
      ? `已托管（${maskedValue}），留空保持不变`
      : placeholderEmpty;

  return (
    <div className="space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label htmlFor={id} className="text-xs font-medium text-[var(--text-secondary)]">
          {label}
        </label>
        <div className="flex items-center gap-1.5">
          {cleared ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-700 dark:text-amber-400">
              待清除
            </span>
          ) : hasStored ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-700 dark:text-emerald-400">
              <Lock className="h-2.5 w-2.5" />
              {maskedValue}
            </span>
          ) : (
            <span className="rounded-full border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-0.5 text-[10px] text-[var(--text-muted)]">
              未配置
            </span>
          )}
          {extraBadge ? (
            <span className="rounded-full border border-sky-500/35 bg-sky-500/10 px-2 py-0.5 text-[10px] text-sky-700 dark:text-sky-300">
              {extraBadge}
            </span>
          ) : null}
        </div>
      </div>

      <div className="flex items-center gap-2">
        <div className="relative min-w-0 flex-1">
          <input
            id={id}
            type={visible ? 'text' : 'password'}
            autoComplete="off"
            spellCheck={false}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            placeholder={placeholder}
            className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] py-2 pr-9 pl-3 font-mono text-xs text-[var(--text-primary)] placeholder:font-sans placeholder:text-[var(--text-muted)] focus:border-sky-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={() => setVisible((prev) => !prev)}
            title={visible ? '隐藏输入' : '显示输入'}
            aria-label={visible ? `隐藏${label}` : `显示${label}`}
            className="absolute top-1/2 right-2.5 -translate-y-1/2 text-[var(--text-muted)] transition hover:text-[var(--text-primary)]"
          >
            {visible ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
          </button>
        </div>

        {hasStored && (
          <button
            type="button"
            onClick={onToggleClear}
            title={cleared ? '取消清除' : '保存时清除已托管密钥'}
            className={[
              'inline-flex shrink-0 items-center gap-1 rounded-lg border px-2.5 py-2 text-xs font-medium transition',
              cleared
                ? 'border-amber-500/50 bg-amber-500/15 text-amber-700 hover:bg-amber-500/20 dark:text-amber-400'
                : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-red-500/40 hover:text-red-600 dark:hover:text-red-400',
            ].join(' ')}
          >
            <Trash2 className="h-3.5 w-3.5" />
            <span>{cleared ? '撤销清除' : '清除'}</span>
          </button>
        )}
      </div>

      {helperText ? (
        <p className="text-[11px] text-[var(--text-muted)]">{helperText}</p>
      ) : null}
    </div>
  );
}

interface ToggleSwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  description?: string;
}

function ToggleSwitch({ checked, onChange, label, description }: ToggleSwitchProps) {
  return (
    <label className="flex cursor-pointer items-start justify-between gap-3 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 px-3 py-2.5">
      <span className="min-w-0">
        <span className="block text-xs font-medium text-[var(--text-primary)]">{label}</span>
        {description ? (
          <span className="mt-0.5 block text-[11px] text-[var(--text-muted)]">{description}</span>
        ) : null}
      </span>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={[
          'relative mt-0.5 inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors',
          checked ? 'bg-sky-600' : 'bg-[var(--border-subtle)]',
        ].join(' ')}
      >
        <span
          className={[
            'inline-block h-3.5 w-3.5 rounded-full bg-white shadow transition-transform',
            checked ? 'translate-x-4.5' : 'translate-x-1',
          ].join(' ')}
        />
      </button>
    </label>
  );
}

export function SettingsPage() {
  const { status: authStatus, loading: authLoading } = useAuth();
  const { applySettings } = useSettings();
  const canLoad =
    !authLoading && Boolean(authStatus && (!authStatus.auth_required || authStatus.authenticated));

  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [form, setForm] = useState<SettingsFormState | null>(null);
  const [baseline, setBaseline] = useState<SettingsFormState | null>(null);
  const [dataSourceTouched, setDataSourceTouched] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [saving, setSaving] = useState<boolean>(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [saveSuccess, setSaveSuccess] = useState<string | null>(null);

  const [testingAI, setTestingAI] = useState<boolean>(false);
  const [aiProbeResult, setAiProbeResult] = useState<TestAIResponse | null>(null);
  const [aiProbeError, setAiProbeError] = useState<string | null>(null);

  const [testingFeishu, setTestingFeishu] = useState<boolean>(false);
  const [feishuProbeResult, setFeishuProbeResult] = useState<TestNotifyResponse | null>(null);
  const [feishuProbeError, setFeishuProbeError] = useState<string | null>(null);

  const [testingPushPlus, setTestingPushPlus] = useState<boolean>(false);
  const [pushPlusProbeResult, setPushPlusProbeResult] = useState<TestNotifyResponse | null>(null);
  const [pushPlusProbeError, setPushPlusProbeError] = useState<string | null>(null);

  const [showFeishuAppFields, setShowFeishuAppFields] = useState<boolean>(false);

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

  const fetchSettings = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setLoadError(null);
    try {
      const data = await getSettings(signal);
      const nextForm = formFromSettings(data);
      setSettings(data);
      applySettings(data);
      setForm(nextForm);
      setBaseline(nextForm);
      setDataSourceTouched(false);
      if (data.feishu.app_id || data.feishu.has_app_secret) {
        setShowFeishuAppFields(true);
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setLoadError(describeError(err, '加载系统设置失败，请稍后重试。'));
    } finally {
      setLoading(false);
    }
  }, [applySettings]);

  useEffect(() => {
    if (!canLoad) return;
    const ctrl = new AbortController();
    void fetchSettings(ctrl.signal);
    void fetchKronosStatus(ctrl.signal);
    return () => ctrl.abort();
  }, [canLoad, fetchSettings, fetchKronosStatus]);

  const isDirty = useMemo(() => {
    if (!form || !baseline) return false;
    return !formsEqual(form, baseline);
  }, [form, baseline]);

  const matchedPreset = useMemo<ProviderPreset | null>(() => {
    if (!settings || !form) return null;
    const normalizedUrl = form.base_url.trim().toLowerCase();
    for (const preset of settings.provider_presets) {
      if (!preset.base_url) continue;
      try {
        const presetHost = new URL(preset.base_url).hostname.toLowerCase();
        const formHost = new URL(
          normalizedUrl.includes('://') ? normalizedUrl : `https://${normalizedUrl}`,
        ).hostname.toLowerCase();
        if (formHost === presetHost || formHost.endsWith(`.${presetHost}`)) {
          return preset;
        }
      } catch {
        // Ignore invalid draft URL while user is typing
      }
    }
    return settings.provider_presets.find((p) => p.id === 'openai_compat') ?? null;
  }, [settings, form]);

  const updateField = <K extends keyof SettingsFormState>(
    key: K,
    value: SettingsFormState[K],
  ) => {
    setSaveError(null);
    setSaveSuccess(null);
    setForm((prev) => (prev ? { ...prev, [key]: value } : prev));
  };

  const applyPreset = (preset: ProviderPreset) => {
    setSaveError(null);
    setSaveSuccess(null);
    setAiProbeResult(null);
    setAiProbeError(null);
    setForm((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        base_url: preset.base_url || prev.base_url,
        model: preset.default_model || prev.model,
        context_window: preset.default_context_window || prev.context_window,
      };
    });
  };

  const handleReset = () => {
    if (!baseline) return;
    setForm({ ...baseline });
    setDataSourceTouched(false);
    setSaveError(null);
    setSaveSuccess(null);
  };

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    if (!form) return;

    setSaving(true);
    setSaveError(null);
    setSaveSuccess(null);

    const payload: SettingsUpdateRequest = {
      provider: {
        model: form.model.trim(),
        base_url: form.base_url.trim(),
        api_key: form.api_key_input.trim() || undefined,
        clear_api_key: form.clear_api_key,
        thinking: form.thinking,
        reasoning_effort: form.reasoning_effort,
        context_window: form.context_window,
      },
      general: {
        decision_stance: form.decision_stance,
        kline_adjust: form.kline_adjust,
        analysis_bar_count: form.analysis_bar_count,
        // Preserve existing desktop MT5 setting unless the user explicitly changed the Web source selector
        ...(settings?.general.last_data_source === 'mt5' && !dataSourceTouched
          ? {}
          : { last_data_source: form.last_data_source }),
        last_symbol: form.last_symbol.trim(),
        last_timeframe: form.last_timeframe.trim(),
        last_tradingview_exchange: form.last_tradingview_exchange.trim(),
        incremental_max_new_bars: form.incremental_max_new_bars,
        decision_confidence_threshold: form.decision_confidence_threshold,
        structure_flip_cooldown_bars: form.structure_flip_cooldown_bars,
        enable_next_bar_prediction: form.enable_next_bar_prediction,
      },
      validation: {
        normalization_mode: form.normalization_mode,
        retry_enabled: form.retry_enabled,
        retry_max: form.retry_max,
      },
      prompt: {
        stage1_inject_pattern_briefs: form.stage1_inject_pattern_briefs,
      },
      feishu: {
        enabled: form.feishu_enabled,
        notify_on_order_only: form.feishu_notify_on_order_only,
        webhook_url: form.feishu_webhook_input.trim() || undefined,
        clear_webhook_url: form.clear_feishu_webhook,
        secret: form.feishu_secret_input.trim() || undefined,
        clear_secret: form.clear_feishu_secret,
        app_id: form.feishu_app_id.trim(),
        app_secret: form.feishu_app_secret_input.trim() || undefined,
        clear_app_secret: form.clear_feishu_app_secret,
      },
      pushplus: {
        enabled: form.pushplus_enabled,
        token: form.pushplus_token_input.trim() || undefined,
        clear_token: form.clear_pushplus_token,
      },
      tushare: {
        token: form.tushare_token_input.trim() || undefined,
        clear_token: form.clear_tushare_token,
      },
      kronos: {
        model_size: form.kronos_model_size,
        device: form.kronos_device,
        lookback: form.kronos_lookback,
        pred_len: form.kronos_pred_len,
        sample_count: form.kronos_sample_count,
        temperature: form.kronos_temperature,
        top_p: form.kronos_top_p,
        inject_into_analysis: form.kronos_inject_into_analysis,
        hf_endpoint: form.kronos_hf_endpoint.trim(),
        local_model_dir: form.kronos_local_model_dir.trim(),
      },
    };

    try {
      const updated = await updateSettings(payload);
      const nextForm = formFromSettings(updated);
      setSettings(updated);
      applySettings(updated);
      setForm(nextForm);
      setBaseline(nextForm);
      setDataSourceTouched(false);
      setSaveSuccess('设置已加密持久化至 config/settings.json 并立即热生效。');
      void fetchKronosStatus();
    } catch (err) {
      setSaveError(describeError(err, '保存设置失败，请检查表单输入后重试。'));
    } finally {
      setSaving(false);
    }
  };

  const handleTestAI = async () => {
    if (!form) return;
    setTestingAI(true);
    setAiProbeResult(null);
    setAiProbeError(null);
    try {
      const res = await testAIConnection({
        model: form.model.trim(),
        base_url: form.base_url.trim(),
        api_key: form.clear_api_key ? '' : form.api_key_input.trim() || undefined,
        thinking: form.thinking,
        reasoning_effort: form.reasoning_effort,
        context_window: form.context_window,
      });
      setAiProbeResult(res);
    } catch (err) {
      setAiProbeError(describeError(err, 'AI 连通性测试请求失败。'));
    } finally {
      setTestingAI(false);
    }
  };

  const handleTestFeishu = async () => {
    if (!form) return;
    setTestingFeishu(true);
    setFeishuProbeResult(null);
    setFeishuProbeError(null);
    try {
      const res = await testNotifyChannel({
        channel: 'feishu',
        webhook_url: form.clear_feishu_webhook
          ? ''
          : form.feishu_webhook_input.trim() || undefined,
        secret: form.clear_feishu_secret ? '' : form.feishu_secret_input.trim() || undefined,
      });
      setFeishuProbeResult(res);
    } catch (err) {
      setFeishuProbeError(describeError(err, '飞书测试推送请求失败。'));
    } finally {
      setTestingFeishu(false);
    }
  };

  const handleTestPushPlus = async () => {
    if (!form) return;
    setTestingPushPlus(true);
    setPushPlusProbeResult(null);
    setPushPlusProbeError(null);
    try {
      const res = await testNotifyChannel({
        channel: 'pushplus',
        token: form.clear_pushplus_token ? '' : form.pushplus_token_input.trim() || undefined,
      });
      setPushPlusProbeResult(res);
    } catch (err) {
      setPushPlusProbeError(describeError(err, 'PushPlus 测试推送请求失败。'));
    } finally {
      setTestingPushPlus(false);
    }
  };

  const handlePreloadKronos = async () => {
    if (!form) return;
    setPreloadingKronos(true);
    setKronosActionResult(null);
    setKronosActionError(null);
    try {
      const res = await preloadKronosModel({
        model_size: form.kronos_model_size,
        device: form.kronos_device,
        hf_endpoint: form.kronos_hf_endpoint.trim(),
        local_model_dir: form.kronos_local_model_dir.trim(),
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

  if (loading && !form) {
    return (
      <div className="mx-auto flex max-w-5xl items-center justify-center rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] py-16 text-sm text-[var(--text-muted)]">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-sky-500" />
        <span>正在加载系统设置…</span>
      </div>
    );
  }

  if (loadError || !settings || !form) {
    return (
      <div className="mx-auto max-w-5xl rounded-xl border border-red-500/35 bg-red-500/10 p-6 text-sm text-red-600 dark:text-red-400">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{loadError ?? '无法读取系统配置。'}</span>
          </div>
          <button
            type="button"
            onClick={() => void fetchSettings()}
            className="rounded-lg border border-red-400/40 px-3 py-1.5 text-xs font-medium hover:bg-red-500/15"
          >
            重新加载
          </button>
        </div>
      </div>
    );
  }

  const profile = settings.provider_profile;
  const profileBadges: Array<{ label: string; active: boolean }> = [
    { label: 'KV 前缀缓存链', active: profile.supports_kv_prefix_chain },
    { label: '多轮思考回放', active: profile.preserve_assistant_reasoning },
    { label: 'Anthropic Messages API', active: profile.uses_anthropic_messages_api },
    { label: 'Claude 自适应思考', active: profile.uses_claude_adaptive_thinking },
    { label: 'MiMo 思考缓存', active: profile.uses_mimo_reasoning_cache },
    { label: '无思考零温度', active: profile.force_zero_temperature_without_thinking },
  ];

  return (
    <form onSubmit={(e) => void handleSave(e)} className="mx-auto flex w-full min-w-0 max-w-5xl flex-col gap-5">
      {/* Page header + action bar (docks cleanly below AppShell sticky h-14 header) */}
      <section className="sticky top-14 z-10 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)]/95 px-3.5 py-3 backdrop-blur sm:px-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-base font-semibold text-[var(--text-primary)]">
              系统设置与推送测试
            </h1>
            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-700 dark:text-emerald-400">
              <ShieldCheck className="h-3 w-3" />
              Fernet 加密托管 · 热生效
            </span>
          </div>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            持久化至共享 <code className="font-mono">config/settings.json</code>，与 PyQt6
            桌面端完全互通；密钥永不回传前端。
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {isDirty ? (
            <span className="rounded-full border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-700 dark:text-amber-400">
              有未保存更改
            </span>
          ) : null}

          <button
            type="button"
            disabled={!isDirty || saving}
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-45"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>重置</span>
          </button>

          <button
            type="submit"
            disabled={saving}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-600 px-3.5 py-1.5 text-xs font-medium text-white shadow-sm transition hover:bg-sky-500 disabled:opacity-50"
          >
            {saving ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Save className="h-3.5 w-3.5" />
            )}
            <span>{saving ? '保存中…' : '保存设置'}</span>
          </button>
        </div>
      </section>

      {/* Global feedback banners */}
      {saveError && (
        <div className="flex items-start gap-2 rounded-xl border border-red-500/35 bg-red-500/10 px-4 py-3 text-xs text-red-600 dark:text-red-400">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span className="min-w-0 break-words whitespace-pre-line">{saveError}</span>
        </div>
      )}
      {saveSuccess && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-4 py-3 text-xs text-emerald-700 dark:text-emerald-400">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{saveSuccess}</span>
        </div>
      )}

      {/* Section 1: AI Provider Profile */}
      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/15 text-sky-500">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                AI Provider Profile（模型与密钥托管）
              </h2>
              <p className="text-[11px] text-[var(--text-muted)]">
                单一 OpenAI 兼容服务商配置，自动解析思考协议、输出上限与缓存能力
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={testingAI}
            onClick={() => void handleTestAI()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-600 transition hover:bg-sky-500/20 disabled:opacity-50 dark:text-sky-300"
          >
            {testingAI ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <PlugZap className="h-3.5 w-3.5" />
            )}
            <span>{testingAI ? '正在测试连接…' : '测试连接'}</span>
          </button>
        </div>

        {/* Provider presets */}
        <div className="mt-4 space-y-2">
          <div className="text-xs font-medium text-[var(--text-secondary)]">服务商预设</div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
            {settings.provider_presets.map((preset) => {
              const active = matchedPreset?.id === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset)}
                  title={preset.description}
                  className={[
                    'rounded-lg border px-2.5 py-2 text-left transition',
                    active
                      ? 'border-sky-500 bg-sky-500/15 text-sky-600 dark:text-sky-300'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 text-[var(--text-secondary)] hover:border-sky-500/40 hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  <div className="truncate text-xs font-semibold">{preset.name}</div>
                  <div className="mt-0.5 truncate font-mono text-[10px] text-[var(--text-muted)]">
                    {preset.default_model || '自定义模型'}
                  </div>
                </button>
              );
            })}
          </div>
          {matchedPreset ? (
            <p className="text-[11px] text-[var(--text-muted)]">{matchedPreset.description}</p>
          ) : null}
        </div>

        {/* Core provider inputs */}
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="space-y-1.5">
            <label
              htmlFor="provider-base-url"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              Base URL
            </label>
            <input
              id="provider-base-url"
              type="url"
              value={form.base_url}
              onChange={(e) => updateField('base_url', e.target.value)}
              placeholder="https://api.deepseek.com"
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-sky-500 focus:outline-none"
            />
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="provider-model"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              模型名称 (Model)
            </label>
            <input
              id="provider-model"
              type="text"
              value={form.model}
              onChange={(e) => updateField('model', e.target.value)}
              placeholder="deepseek-flash"
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-sky-500 focus:outline-none"
            />
            {matchedPreset && matchedPreset.suggested_models.length > 0 ? (
              <div className="flex flex-wrap items-center gap-1 pt-0.5">
                <span className="text-[10px] text-[var(--text-muted)]">常用：</span>
                {matchedPreset.suggested_models.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => updateField('model', m)}
                    className={[
                      'rounded border px-1.5 py-0.5 font-mono text-[10px] transition',
                      form.model === m
                        ? 'border-sky-500/50 bg-sky-500/15 text-sky-500 dark:text-sky-300'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    {m}
                  </button>
                ))}
              </div>
            ) : null}
          </div>
        </div>

        {/* Masked API Key */}
        <div className="mt-4">
          <SecretInput
            id="provider-api-key"
            label="API Key"
            hasStored={settings.provider.has_api_key}
            maskedValue={settings.provider.api_key_masked}
            value={form.api_key_input}
            cleared={form.clear_api_key}
            placeholderEmpty="请输入服务商 API Key（如 sk-...）"
            helperText="保存时使用 Fernet 对称加密写入 config/settings.json（密钥存放于 config/secret.key，权限 0600）。留空即可保留当前密钥。"
            onChange={(val) => {
              setForm((prev) =>
                prev
                  ? {
                      ...prev,
                      api_key_input: val,
                      clear_api_key: val.trim() ? false : prev.clear_api_key,
                    }
                  : prev,
              );
              setSaveError(null);
              setSaveSuccess(null);
            }}
            onToggleClear={() =>
              setForm((prev) =>
                prev
                  ? {
                      ...prev,
                      clear_api_key: !prev.clear_api_key,
                      api_key_input: !prev.clear_api_key ? '' : prev.api_key_input,
                    }
                  : prev,
              )
            }
          />
        </div>

        {/* Thinking, Reasoning Effort, Context Window */}
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-3">
          <ToggleSwitch
            checked={form.thinking}
            onChange={(val) => updateField('thinking', val)}
            label="启用 Thinking（深度推理）"
            description="关闭时仅输出结构化 JSON，速度更快"
          />

          <div className="space-y-1.5">
            <div className="text-xs font-medium text-[var(--text-secondary)]">
              思考强度 (Reasoning Effort)
            </div>
            <div className="grid grid-cols-2 gap-1 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-1 sm:grid-cols-4 md:grid-cols-2">
              {REASONING_EFFORTS.map((item) => (
                <button
                  key={item.value}
                  type="button"
                  disabled={!form.thinking}
                  onClick={() => updateField('reasoning_effort', item.value)}
                  className={[
                    'rounded-md px-2 py-1 text-[11px] font-medium transition disabled:opacity-45',
                    form.reasoning_effort === item.value
                      ? 'bg-sky-600 text-white'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                  ].join(' ')}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="provider-context-window"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              上下文窗口 (Context Window)
            </label>
            <input
              id="provider-context-window"
              type="number"
              min={1024}
              max={10000000}
              step={1024}
              value={form.context_window}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('context_window', parsed);
              }}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
            />
            <p className="text-[11px] text-[var(--text-muted)]">
              当前约 {formatTokenCount(form.context_window)} tokens
            </p>
          </div>
        </div>

        {/* Resolved Provider Profile capabilities card */}
        <div className="mt-4 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/65 p-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="min-w-0 break-words text-xs font-semibold text-[var(--text-primary)]">
              已解析 Provider Profile：{profile.display_name}
              <span className="ml-2 break-all font-mono text-[11px] font-normal text-[var(--text-muted)]">
                ({profile.provider_id} · protocol={profile.thinking_protocol} · max_out=
                {formatTokenCount(profile.max_output_tokens)})
              </span>
            </div>
            <span className="text-[11px] text-[var(--text-muted)]">{profile.status_label}</span>
          </div>

          <div className="mt-2.5 flex flex-wrap gap-1.5">
            {profileBadges.map((badge) => (
              <span
                key={badge.label}
                className={[
                  'rounded-full border px-2 py-0.5 text-[11px] font-medium',
                  badge.active
                    ? 'border-sky-500/35 bg-sky-500/15 text-sky-600 dark:text-sky-300'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-panel)] text-[var(--text-muted)] line-through decoration-[var(--text-muted)]/60',
                ].join(' ')}
              >
                {badge.label}
              </span>
            ))}
          </div>
        </div>

        {/* AI Probe inline result */}
        {aiProbeResult && (
          <div
            className={[
              'mt-3 flex items-start gap-2 rounded-xl border px-3.5 py-2.5 text-xs',
              aiProbeResult.ok
                ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                : 'border-red-500/35 bg-red-500/10 text-red-600 dark:text-red-400',
            ].join(' ')}
          >
            {aiProbeResult.ok ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
            ) : (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            )}
            <div className="min-w-0 space-y-0.5">
              <div className="font-medium">{aiProbeResult.message}</div>
              <div className="text-[11px] opacity-85 tabular-nums">
                Provider: {aiProbeResult.display_name} · Model: {aiProbeResult.model || '—'} · 耗时:{' '}
                {aiProbeResult.latency_ms}ms
                {aiProbeResult.status_code ? ` · HTTP ${aiProbeResult.status_code}` : ''}
                {aiProbeResult.reply_preview ? ` · 回复: ${aiProbeResult.reply_preview}` : ''}
              </div>
            </div>
          </div>
        )}
        {aiProbeError && (
          <div className="mt-3 flex items-center gap-2 rounded-xl border border-red-500/35 bg-red-500/10 px-3.5 py-2.5 text-xs text-red-600 dark:text-red-400">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span className="min-w-0 break-words">{aiProbeError}</span>
          </div>
        )}
      </section>

      {/* Section 2: Trading & Data Preferences */}
      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 sm:p-5">
        <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] pb-3">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-indigo-500/15 text-indigo-600 dark:text-indigo-400">
            <SlidersHorizontal className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">交易与数据偏好</h2>
            <p className="text-[11px] text-[var(--text-muted)]">
              控制默认决策档位、A 股复权口径、分析窗口根数与 Stage Adjudicator 校验严格度
            </p>
          </div>
        </div>

        {/* Decision stance */}
        <div className="mt-4 space-y-2">
          <div className="text-xs font-medium text-[var(--text-secondary)]">默认决策档位</div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
            {DECISION_STANCES.map((stance) => {
              const active = form.decision_stance === stance.value;
              return (
                <button
                  key={stance.value}
                  type="button"
                  onClick={() => updateField('decision_stance', stance.value)}
                  className={[
                    'rounded-lg border p-3 text-left transition',
                    active
                      ? 'border-sky-500 bg-sky-500/15 text-sky-600 dark:text-sky-300'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 text-[var(--text-secondary)] hover:border-sky-500/40',
                  ].join(' ')}
                >
                  <div className="text-xs font-semibold">{stance.title}</div>
                  <div className="mt-1 text-[11px] leading-relaxed text-[var(--text-muted)]">
                    {stance.hint}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Price adjustment + Validation mode */}
        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="space-y-2">
            <div className="text-xs font-medium text-[var(--text-secondary)]">
              A 股复权方式（保存即热生效）
            </div>
            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
              {KLINE_ADJUST_OPTIONS.map((opt) => {
                const active = form.kline_adjust === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => updateField('kline_adjust', opt.value)}
                    className={[
                      'rounded-lg border px-2.5 py-2 text-left transition',
                      active
                        ? 'border-sky-500 bg-sky-500/15 text-sky-600 dark:text-sky-300'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    <div className="text-xs font-semibold">{opt.label}</div>
                    <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">{opt.hint}</div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-xs font-medium text-[var(--text-secondary)]">
              Stage Adjudicator 校验模式
            </div>
            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
              {(
                [
                  {
                    value: 'lenient' as NormalizationMode,
                    label: '宽松模式 (lenient)',
                    hint: '推荐 · 自动规范同义标签与格式容错',
                  },
                  {
                    value: 'strict' as NormalizationMode,
                    label: '严格模式 (strict)',
                    hint: '严格校验字段枚举与结构一致性',
                  },
                ] as const
              ).map((opt) => {
                const active = form.normalization_mode === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => updateField('normalization_mode', opt.value)}
                    className={[
                      'rounded-lg border px-3 py-2 text-left transition',
                      active
                        ? 'border-sky-500 bg-sky-500/15 text-sky-600 dark:text-sky-300'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]/60 text-[var(--text-secondary)] hover:text-[var(--text-primary)]',
                    ].join(' ')}
                  >
                    <div className="text-xs font-semibold">{opt.label}</div>
                    <div className="mt-0.5 text-[10px] text-[var(--text-muted)]">{opt.hint}</div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Numeric parameters */}
        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="space-y-1.5">
            <label
              htmlFor="analysis-bar-count"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              默认分析 K 线根数
            </label>
            <input
              id="analysis-bar-count"
              type="number"
              min={2}
              max={5000}
              value={form.analysis_bar_count}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('analysis_bar_count', parsed);
              }}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
            />
            <div className="flex flex-wrap gap-1">
              {QUICK_BAR_COUNTS.map((cnt) => (
                <button
                  key={cnt}
                  type="button"
                  onClick={() => updateField('analysis_bar_count', cnt)}
                  className={[
                    'rounded border px-1.5 py-0.5 text-[10px] tabular-nums transition',
                    form.analysis_bar_count === cnt
                      ? 'border-sky-500/50 bg-sky-500/15 text-sky-500 dark:text-sky-300'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)]',
                  ].join(' ')}
                >
                  {cnt}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="incremental-max-bars"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              增量分析最大新增 K 线
            </label>
            <input
              id="incremental-max-bars"
              type="number"
              min={0}
              max={500}
              value={form.incremental_max_new_bars}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('incremental_max_new_bars', parsed);
              }}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
            />
            <p className="text-[11px] text-[var(--text-muted)]">设为 0 关闭增量分析</p>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="confidence-threshold"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              下单置信度门槛 (0–100)
            </label>
            <input
              id="confidence-threshold"
              type="number"
              min={0}
              max={100}
              value={form.decision_confidence_threshold}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('decision_confidence_threshold', parsed);
              }}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
            />
            <p className="text-[11px] text-[var(--text-muted)]">0 = 不额外过滤</p>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="flip-cooldown-bars"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              结构反转冷却根数
            </label>
            <input
              id="flip-cooldown-bars"
              type="number"
              min={1}
              max={50}
              value={form.structure_flip_cooldown_bars}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('structure_flip_cooldown_bars', parsed);
              }}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] tabular-nums focus:border-sky-500 focus:outline-none"
            />
            <p className="text-[11px] text-[var(--text-muted)]">同结构位反向冷却期</p>
          </div>
        </div>

        {/* Data source & default symbol */}
        <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="space-y-1.5 sm:col-span-2">
            <label
              htmlFor="default-data-source"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              默认数据源
            </label>
            <select
              id="default-data-source"
              value={form.last_data_source}
              onChange={(e) => {
                setDataSourceTouched(true);
                updateField('last_data_source', e.target.value as WebSettingsDataSourceKind);
              }}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            >
              {DATA_SOURCE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            {settings.general.last_data_source === 'mt5' && !dataSourceTouched && (
              <p className="text-[11px] text-[var(--text-muted)]">
                检测到桌面端配置为 Windows 专属数据源；保存其他设置时将保留原配置，手动切换选项后立即改用 Web 数据源。
              </p>
            )}
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="default-symbol"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              默认标的
            </label>
            <input
              id="default-symbol"
              type="text"
              value={form.last_symbol}
              onChange={(e) => updateField('last_symbol', e.target.value)}
              placeholder="000001 / XAUUSD"
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            />
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="default-timeframe"
              className="text-xs font-medium text-[var(--text-secondary)]"
            >
              默认周期
            </label>
            <input
              id="default-timeframe"
              type="text"
              value={form.last_timeframe}
              onChange={(e) => updateField('last_timeframe', e.target.value)}
              placeholder="1d / 15m"
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] focus:border-sky-500 focus:outline-none"
            />
          </div>
        </div>

        {/* Advanced validation & prompt toggles */}
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-3">
          <ToggleSwitch
            checked={form.retry_enabled}
            onChange={(val) => updateField('retry_enabled', val)}
            label={`校验失败自动续写重试（最多 ${form.retry_max} 次）`}
            description="结构或格式违规时由 Stage Adjudicator 自动纠偏"
          />
          <ToggleSwitch
            checked={form.stage1_inject_pattern_briefs}
            onChange={(val) => updateField('stage1_inject_pattern_briefs', val)}
            label="Stage 1 注入形态速查表"
            description="降低漏标形态概率，提升策略路由准确率"
          />
          <ToggleSwitch
            checked={form.enable_next_bar_prediction}
            onChange={(val) => updateField('enable_next_bar_prediction', val)}
            label="启用下根 K 线方向预期"
            description="关闭时节省输出 token（推荐默认关闭）"
          />
        </div>

        {/* Optional Tushare Token */}
        <div className="mt-4 border-t border-[var(--border-subtle)] pt-4">
          <SecretInput
            id="tushare-token"
            label="Tushare Pro Token（可选）"
            hasStored={settings.tushare.has_token}
            maskedValue={settings.tushare.token_masked}
            value={form.tushare_token_input}
            cleared={form.clear_tushare_token}
            placeholderEmpty="仅使用 Tushare 数据源时填写"
            onChange={(val) =>
              setForm((prev) =>
                prev
                  ? {
                      ...prev,
                      tushare_token_input: val,
                      clear_tushare_token: val.trim() ? false : prev.clear_tushare_token,
                    }
                  : prev,
              )
            }
            onToggleClear={() =>
              setForm((prev) =>
                prev
                  ? {
                      ...prev,
                      clear_tushare_token: !prev.clear_tushare_token,
                      tushare_token_input: !prev.clear_tushare_token ? '' : prev.tushare_token_input,
                    }
                  : prev,
              )
            }
          />
        </div>
      </section>

      {/* Section 3: Kronos K-Line Forecasting & Environment Readiness */}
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
              const active = form.kronos_model_size === m.value;
              return (
                <button
                  key={m.value}
                  type="button"
                  onClick={() => updateField('kronos_model_size', m.value)}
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
                const active = form.kronos_device === dev.value;
                return (
                  <button
                    key={dev.value}
                    type="button"
                    onClick={() => updateField('kronos_device', dev.value)}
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

          <ToggleSwitch
            checked={form.kronos_inject_into_analysis}
            onChange={(val) => updateField('kronos_inject_into_analysis', val)}
            label="默认在 AI 分析时注入 Kronos 软参考"
            description="仅注入 Stage 2 交易决策与快速扫描，Stage 1 保持 100% 纯 PA"
          />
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
              value={form.kronos_lookback}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('kronos_lookback', parsed);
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
              value={form.kronos_pred_len}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('kronos_pred_len', parsed);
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
              value={form.kronos_sample_count}
              onChange={(e) => {
                const parsed = Number.parseInt(e.target.value, 10);
                if (!Number.isNaN(parsed)) updateField('kronos_sample_count', parsed);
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
              value={form.kronos_temperature}
              onChange={(e) => {
                const parsed = Number.parseFloat(e.target.value);
                if (!Number.isNaN(parsed)) updateField('kronos_temperature', parsed);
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
              value={form.kronos_top_p}
              onChange={(e) => {
                const parsed = Number.parseFloat(e.target.value);
                if (!Number.isNaN(parsed)) updateField('kronos_top_p', parsed);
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
                  onClick={() => updateField('kronos_hf_endpoint', KRONOS_HF_MIRROR_URL)}
                  className="rounded border border-violet-500/40 bg-violet-500/10 px-2 py-0.5 text-[10px] font-medium text-violet-600 transition hover:bg-violet-500/20 dark:text-violet-300"
                >
                  一键填入 {KRONOS_HF_MIRROR_URL}
                </button>
                {form.kronos_hf_endpoint ? (
                  <button
                    type="button"
                    onClick={() => updateField('kronos_hf_endpoint', '')}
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
              value={form.kronos_hf_endpoint}
              onChange={(e) => updateField('kronos_hf_endpoint', e.target.value)}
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
              value={form.kronos_local_model_dir}
              onChange={(e) => updateField('kronos_local_model_dir', e.target.value)}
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

      {/* Section 4: Notification Channels & Live Test Push */}
      <section className="rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-panel)] p-4 sm:p-5">
        <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] pb-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-500/15 text-emerald-500">
            <Bell className="h-4 w-4" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-[var(--text-primary)]">
              通知与推送测试（飞书 / PushPlus）
            </h2>
            <p className="text-[11px] text-[var(--text-muted)]">
              下单信号触发时自动推送；所有 Webhook 与 Token 均脱敏托管，可一键发送实时测试消息
            </p>
          </div>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-2">
          {/* Feishu Card */}
          <div className="flex min-w-0 flex-col gap-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-3.5 sm:p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  飞书群自定义机器人
                </h3>
                <p className="text-[11px] text-[var(--text-muted)]">
                  支持交互卡片消息、HMAC 签名校验与可选 K 线截图上传
                </p>
              </div>
              <button
                type="button"
                disabled={testingFeishu}
                onClick={() => void handleTestFeishu()}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-600 transition hover:bg-emerald-500/20 disabled:opacity-50 dark:text-emerald-300"
              >
                {testingFeishu ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                <span>{testingFeishu ? '发送中…' : '发送测试推送'}</span>
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <ToggleSwitch
                checked={form.feishu_enabled}
                onChange={(val) => updateField('feishu_enabled', val)}
                label="启用飞书通知"
              />
              <ToggleSwitch
                checked={form.feishu_notify_on_order_only}
                onChange={(val) => updateField('feishu_notify_on_order_only', val)}
                label="仅下单机会时推送"
              />
            </div>

            <SecretInput
              id="feishu-webhook-url"
              label="Webhook URL"
              hasStored={settings.feishu.has_webhook_url}
              maskedValue={settings.feishu.webhook_url_masked}
              value={form.feishu_webhook_input}
              cleared={form.clear_feishu_webhook}
              placeholderEmpty="https://open.feishu.cn/open-apis/bot/v2/hook/xxxxxx"
              onChange={(val) =>
                setForm((prev) =>
                  prev
                    ? {
                        ...prev,
                        feishu_webhook_input: val,
                        clear_feishu_webhook: val.trim() ? false : prev.clear_feishu_webhook,
                      }
                    : prev,
                )
              }
              onToggleClear={() =>
                setForm((prev) =>
                  prev
                    ? {
                        ...prev,
                        clear_feishu_webhook: !prev.clear_feishu_webhook,
                        feishu_webhook_input: !prev.clear_feishu_webhook
                          ? ''
                          : prev.feishu_webhook_input,
                      }
                    : prev,
                )
              }
            />

            <SecretInput
              id="feishu-secret"
              label="签名校验密钥 (Secret，可选)"
              hasStored={settings.feishu.has_secret}
              maskedValue={settings.feishu.secret_masked}
              value={form.feishu_secret_input}
              cleared={form.clear_feishu_secret}
              placeholderEmpty="未启用签名校验可留空"
              onChange={(val) =>
                setForm((prev) =>
                  prev
                    ? {
                        ...prev,
                        feishu_secret_input: val,
                        clear_feishu_secret: val.trim() ? false : prev.clear_feishu_secret,
                      }
                    : prev,
                )
              }
              onToggleClear={() =>
                setForm((prev) =>
                  prev
                    ? {
                        ...prev,
                        clear_feishu_secret: !prev.clear_feishu_secret,
                        feishu_secret_input: !prev.clear_feishu_secret
                          ? ''
                          : prev.feishu_secret_input,
                      }
                    : prev,
                )
              }
            />

            {/* Optional Feishu App credentials for chart image upload */}
            <div className="border-t border-[var(--border-subtle)] pt-2">
              <button
                type="button"
                onClick={() => setShowFeishuAppFields((v) => !v)}
                className="flex w-full items-center justify-between text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              >
                <span>企业自建应用凭证（可选 · 用于附带 K 线图表截图）</span>
                {showFeishuAppFields ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>

              {showFeishuAppFields && (
                <div className="mt-3 space-y-3">
                  <div className="space-y-1.5">
                    <label
                      htmlFor="feishu-app-id"
                      className="text-xs font-medium text-[var(--text-secondary)]"
                    >
                      App ID
                    </label>
                    <input
                      id="feishu-app-id"
                      type="text"
                      value={form.feishu_app_id}
                      onChange={(e) => updateField('feishu_app_id', e.target.value)}
                      placeholder="cli_xxxxxxxxxxxxxxxx"
                      className="w-full rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 py-2 font-mono text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-sky-500 focus:outline-none"
                    />
                  </div>

                  <SecretInput
                    id="feishu-app-secret"
                    label="App Secret"
                    hasStored={settings.feishu.has_app_secret}
                    maskedValue={settings.feishu.app_secret_masked}
                    value={form.feishu_app_secret_input}
                    cleared={form.clear_feishu_app_secret}
                    placeholderEmpty="企业自建应用 App Secret"
                    onChange={(val) =>
                      setForm((prev) =>
                        prev
                          ? {
                              ...prev,
                              feishu_app_secret_input: val,
                              clear_feishu_app_secret: val.trim()
                                ? false
                                : prev.clear_feishu_app_secret,
                            }
                          : prev,
                      )
                    }
                    onToggleClear={() =>
                      setForm((prev) =>
                        prev
                          ? {
                              ...prev,
                              clear_feishu_app_secret: !prev.clear_feishu_app_secret,
                              feishu_app_secret_input: !prev.clear_feishu_app_secret
                                ? ''
                                : prev.feishu_app_secret_input,
                            }
                          : prev,
                      )
                    }
                  />
                </div>
              )}
            </div>

            {feishuProbeResult && (
              <div
                className={[
                  'flex items-start gap-2 rounded-lg border px-3 py-2 text-xs',
                  feishuProbeResult.ok
                    ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                    : 'border-red-500/35 bg-red-500/10 text-red-600 dark:text-red-400',
                ].join(' ')}
              >
                {feishuProbeResult.ok ? (
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                ) : (
                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                )}
                <div className="min-w-0">
                  <div>{feishuProbeResult.message}</div>
                  <div className="mt-0.5 text-[10px] opacity-80 tabular-nums">
                    耗时 {feishuProbeResult.latency_ms}ms
                    {feishuProbeResult.error_code ? ` · code=${feishuProbeResult.error_code}` : ''}
                  </div>
                </div>
              </div>
            )}
            {feishuProbeError && (
              <div className="flex items-center gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
                <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                <span className="min-w-0 break-words">{feishuProbeError}</span>
              </div>
            )}
          </div>

          {/* PushPlus Card */}
          <div className="flex min-w-0 flex-col gap-3.5 rounded-xl border border-[var(--border-subtle)] bg-[var(--bg-elevated)]/40 p-3.5 sm:p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                  PushPlus 微信推送
                </h3>
                <p className="text-[11px] text-[var(--text-muted)]">
                  与飞书并行独立推送 HTML 信号，支持通过环境变量 <code className="font-mono">PUSHPLUS_TOKEN</code> 注入
                </p>
              </div>
              <button
                type="button"
                disabled={testingPushPlus}
                onClick={() => void handleTestPushPlus()}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-600 transition hover:bg-emerald-500/20 disabled:opacity-50 dark:text-emerald-300"
              >
                {testingPushPlus ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Send className="h-3.5 w-3.5" />
                )}
                <span>{testingPushPlus ? '发送中…' : '发送测试推送'}</span>
              </button>
            </div>

            <ToggleSwitch
              checked={form.pushplus_enabled}
              onChange={(val) => updateField('pushplus_enabled', val)}
              label="启用 PushPlus 推送"
              description="开启前需配置下方 Token 或在环境中设置 PUSHPLUS_TOKEN"
            />

            <SecretInput
              id="pushplus-token"
              label="PushPlus Token"
              hasStored={settings.pushplus.has_token}
              maskedValue={settings.pushplus.token_masked}
              value={form.pushplus_token_input}
              cleared={form.clear_pushplus_token}
              placeholderEmpty="请输入 PushPlus 平台获取的 Token"
              extraBadge={
                settings.pushplus.has_env_token ? '环境变量 PUSHPLUS_TOKEN 已就绪' : undefined
              }
              helperText="保存时自动加密写入 config/settings.json，测试推送将向您的微信发送一条确认消息。"
              onChange={(val) =>
                setForm((prev) =>
                  prev
                    ? {
                        ...prev,
                        pushplus_token_input: val,
                        clear_pushplus_token: val.trim() ? false : prev.clear_pushplus_token,
                      }
                    : prev,
                )
              }
              onToggleClear={() =>
                setForm((prev) =>
                  prev
                    ? {
                        ...prev,
                        clear_pushplus_token: !prev.clear_pushplus_token,
                        pushplus_token_input: !prev.clear_pushplus_token
                          ? ''
                          : prev.pushplus_token_input,
                      }
                    : prev,
                )
              }
            />

            {pushPlusProbeResult && (
              <div
                className={[
                  'flex items-start gap-2 rounded-lg border px-3 py-2 text-xs',
                  pushPlusProbeResult.ok
                    ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300'
                    : 'border-red-500/35 bg-red-500/10 text-red-600 dark:text-red-400',
                ].join(' ')}
              >
                {pushPlusProbeResult.ok ? (
                  <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                ) : (
                  <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                )}
                <div className="min-w-0">
                  <div>{pushPlusProbeResult.message}</div>
                  <div className="mt-0.5 text-[10px] opacity-80 tabular-nums">
                    耗时 {pushPlusProbeResult.latency_ms}ms
                    {pushPlusProbeResult.error_code
                      ? ` · code=${pushPlusProbeResult.error_code}`
                      : ''}
                  </div>
                </div>
              </div>
            )}
            {pushPlusProbeError && (
              <div className="flex items-center gap-2 rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-2 text-xs text-red-600 dark:text-red-400">
                <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                <span className="min-w-0 break-words">{pushPlusProbeError}</span>
              </div>
            )}
          </div>
        </div>
      </section>
    </form>
  );
}
