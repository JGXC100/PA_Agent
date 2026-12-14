import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';

import { ApiError, onApiUnauthorized, webApi } from '../api/client';
import type { AuthStatusResponse } from '../api/types';

interface AuthContextValue {
  status: AuthStatusResponse | null;
  loading: boolean;
  loginError: string | null;
  submitting: boolean;
  login: (password: string) => Promise<boolean>;
  logout: () => Promise<void>;
  refreshStatus: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatusResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [loginError, setLoginError] = useState<string | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const next = await webApi.getAuthStatus();
      setStatus(next);
      setLoginError(null);
    } catch {
      // Keep previous status if network temporarily unavailable
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    return onApiUnauthorized(() => {
      setStatus((prev) => ({
        auth_required: true,
        authenticated: false,
        auth_mode: prev?.auth_mode ?? 'password',
      }));
    });
  }, []);

  const login = useCallback(async (password: string): Promise<boolean> => {
    setSubmitting(true);
    setLoginError(null);
    try {
      await webApi.login(password);
      await refreshStatus();
      return true;
    } catch (err) {
      if (err instanceof ApiError) {
        setLoginError(err.message);
      } else {
        setLoginError('登录失败，请检查网络连接');
      }
      return false;
    } finally {
      setSubmitting(false);
    }
  }, [refreshStatus]);

  const logout = useCallback(async () => {
    try {
      await webApi.logout();
    } finally {
      await refreshStatus();
    }
  }, [refreshStatus]);

  const value = useMemo<AuthContextValue>(
    () => ({
      status,
      loading,
      loginError,
      submitting,
      login,
      logout,
      refreshStatus,
    }),
    [status, loading, loginError, submitting, login, logout, refreshStatus],
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used within AuthProvider');
  }
  return ctx;
}
