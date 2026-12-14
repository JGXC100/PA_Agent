import type {
  AuthStatusResponse,
  ErrorEnvelope,
  HealthResponse,
  LoginResponse,
  MarketKlinesResponse,
  MarketSourcesResponse,
  MarketSymbolsResponse,
  SSEEventFrame,
} from './types';

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly detail: unknown;

  constructor(status: number, code: string, message: string, detail: unknown = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

type UnauthorizedListener = () => void;
const unauthorizedListeners = new Set<UnauthorizedListener>();

export function onApiUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

function notifyUnauthorized(): void {
  for (const listener of unauthorizedListeners) {
    listener();
  }
}

async function parseError(response: Response): Promise<ApiError> {
  try {
    const body = (await response.json()) as Partial<ErrorEnvelope>;
    if (body?.error && typeof body.error.message === 'string') {
      return new ApiError(
        response.status,
        body.error.code || `http_${response.status}`,
        body.error.message,
        body.error.detail ?? null,
      );
    }
  } catch {
    // Non-JSON response fallback
  }
  return new ApiError(
    response.status,
    `http_${response.status}`,
    response.statusText || `HTTP ${response.status}`,
  );
}

export async function apiRequest<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body !== undefined && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const response = await fetch(path, {
    ...options,
    headers,
    credentials: 'include',
  });

  if (!response.ok) {
    const err = await parseError(response);
    if (response.status === 401 && !path.startsWith('/api/auth/')) {
      notifyUnauthorized();
    }
    throw err;
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  return apiRequest<T>(path, { method: 'GET', signal });
}

export function apiPost<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  return apiRequest<T>(path, {
    method: 'POST',
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
}

export function apiPut<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  return apiRequest<T>(path, {
    method: 'PUT',
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
}

export function apiDelete<T>(path: string, signal?: AbortSignal): Promise<T> {
  return apiRequest<T>(path, { method: 'DELETE', signal });
}

export interface SubscribeSSEOptions {
  afterId?: number;
  onEvent: (frame: SSEEventFrame) => void;
  onError?: (err: Error) => void;
  onDone?: () => void;
  signal?: AbortSignal;
}

/**
 * Reusable fetch-based SSE reader supporting ``after_id`` replay and AbortSignal.
 * Shared across T3 (analysis), T4 (followup), T5 (scanner), and T6 (backtest).
 */
export async function subscribeSSE(
  url: string,
  options: SubscribeSSEOptions,
): Promise<void> {
  const sep = url.includes('?') ? '&' : '?';
  const target =
    options.afterId && options.afterId > 0
      ? `${url}${sep}after_id=${encodeURIComponent(String(options.afterId))}`
      : url;

  const response = await fetch(target, {
    method: 'GET',
    headers: {
      Accept: 'text/event-stream',
      ...(options.afterId && options.afterId > 0
        ? { 'Last-Event-ID': String(options.afterId) }
        : {}),
    },
    credentials: 'include',
    signal: options.signal,
  });

  if (!response.ok) {
    const err = await parseError(response);
    if (response.status === 401) {
      notifyUnauthorized();
    }
    throw err;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    options.onDone?.();
    return;
  }

  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const flushBlock = (block: string): void => {
    const lines = block.split(/\r?\n/);
    let id = 0;
    let event = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (!line || line.startsWith(':')) continue;
      if (line.startsWith('id:')) {
        const parsed = Number.parseInt(line.slice(3).trim(), 10);
        if (!Number.isNaN(parsed)) id = parsed;
      } else if (line.startsWith('event:')) {
        event = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    try {
      const data = JSON.parse(rawData) as Record<string, unknown>;
      options.onEvent({ id, event, data });
    } catch {
      options.onEvent({ id, event, data: { raw: rawData } });
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let sepIdx = buffer.indexOf('\n\n');
      while (sepIdx !== -1) {
        const block = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + 2);
        flushBlock(block);
        sepIdx = buffer.indexOf('\n\n');
      }
    }
    if (buffer.trim()) {
      flushBlock(buffer);
    }
    options.onDone?.();
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      return;
    }
    const wrapped = err instanceof Error ? err : new Error(String(err));
    options.onError?.(wrapped);
    throw wrapped;
  } finally {
    reader.releaseLock();
  }
}

export const webApi = {
  getHealth: (signal?: AbortSignal) => apiGet<HealthResponse>('/api/health', signal),
  getAuthStatus: (signal?: AbortSignal) =>
    apiGet<AuthStatusResponse>('/api/auth/status', signal),
  login: (password: string) => apiPost<LoginResponse>('/api/auth/login', { password }),
  logout: () => apiPost<LoginResponse>('/api/auth/logout'),
  getMarketSources: (signal?: AbortSignal) =>
    apiGet<MarketSourcesResponse>('/api/market/sources', signal),
  searchMarketSymbols: (source: string, query: string, limit = 25, signal?: AbortSignal) => {
    const params = new URLSearchParams({
      source,
      q: query,
      limit: String(limit),
    });
    return apiGet<MarketSymbolsResponse>(`/api/market/symbols?${params.toString()}`, signal);
  },
  getMarketKlines: (
    params: {
      source: string;
      symbol: string;
      tf: string;
      bars: number;
      exchange?: string;
    },
    signal?: AbortSignal,
  ) => {
    const qs = new URLSearchParams({
      source: params.source,
      symbol: params.symbol,
      tf: params.tf,
      bars: String(params.bars),
    });
    if (params.exchange) {
      qs.set('exchange', params.exchange);
    }
    return apiGet<MarketKlinesResponse>(`/api/market/klines?${qs.toString()}`, signal);
  },
};
