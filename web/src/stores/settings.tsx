import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';

import { ApiError } from '../api/client';
import { getSettings, type SettingsResponse } from '../api/settings';
import { useAuth } from './auth';

interface SettingsContextValue {
  settings: SettingsResponse | null;
  loading: boolean;
  error: string | null;
  refreshSettings: (signal?: AbortSignal) => Promise<SettingsResponse | null>;
  applySettings: (next: SettingsResponse) => void;
}

const SettingsContext = createContext<SettingsContextValue | null>(null);

export function SettingsProvider({ children }: { children: ReactNode }) {
  const { status: authStatus, loading: authLoading } = useAuth();
  const canLoad =
    !authLoading && Boolean(authStatus && (!authStatus.auth_required || authStatus.authenticated));

  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const applySettings = useCallback((next: SettingsResponse) => {
    setSettings(next);
    setError(null);
  }, []);

  const refreshSettings = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    try {
      const data = await getSettings(signal);
      setSettings(data);
      return data;
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        return null;
      }
      if (err instanceof ApiError) {
        setError(err.message);
      } else if (err instanceof Error && err.message) {
        setError(err.message);
      } else {
        setError('加载全局系统设置失败');
      }
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!canLoad) {
      if (!authLoading && authStatus?.auth_required && !authStatus.authenticated) {
        setSettings(null);
      }
      return;
    }
    const ctrl = new AbortController();
    void refreshSettings(ctrl.signal);
    return () => ctrl.abort();
  }, [canLoad, authLoading, authStatus?.auth_required, authStatus?.authenticated, refreshSettings]);

  const value = useMemo<SettingsContextValue>(
    () => ({
      settings,
      loading,
      error,
      refreshSettings,
      applySettings,
    }),
    [settings, loading, error, refreshSettings, applySettings],
  );

  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}

export function useSettings(): SettingsContextValue {
  const ctx = useContext(SettingsContext);
  if (!ctx) {
    throw new Error('useSettings must be used within SettingsProvider');
  }
  return ctx;
}
