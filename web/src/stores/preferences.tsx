import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';

export type ThemeMode = 'dark' | 'light';
export type ColorSchemeMode = 'cn_red_up' | 'intl_green_up';

export interface MarketColorPalette {
  upColor: string;
  downColor: string;
  upVolumeColor: string;
  downVolumeColor: string;
  upTextClass: string;
  downTextClass: string;
  upBadgeClass: string;
  downBadgeClass: string;
  label: string;
}

interface PreferencesContextValue {
  theme: ThemeMode;
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  colorScheme: ColorSchemeMode;
  setColorScheme: (scheme: ColorSchemeMode) => void;
  toggleColorScheme: () => void;
  palette: MarketColorPalette;
}

const THEME_STORAGE_KEY = 'pa_web_theme';
const COLOR_SCHEME_STORAGE_KEY = 'pa_web_color_scheme';

function readStoredTheme(): ThemeMode {
  try {
    const val = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (val === 'light' || val === 'dark') return val;
  } catch {
    // Ignore storage failures
  }
  return 'dark';
}

function readStoredColorScheme(): ColorSchemeMode {
  try {
    const val = window.localStorage.getItem(COLOR_SCHEME_STORAGE_KEY);
    if (val === 'cn_red_up' || val === 'intl_green_up') return val;
  } catch {
    // Ignore storage failures
  }
  return 'cn_red_up';
}

const PreferencesContext = createContext<PreferencesContextValue | null>(null);

export function PreferencesProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<ThemeMode>(readStoredTheme);
  const [colorScheme, setColorSchemeState] = useState<ColorSchemeMode>(readStoredColorScheme);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage failures
    }
  }, [theme]);

  useEffect(() => {
    try {
      window.localStorage.setItem(COLOR_SCHEME_STORAGE_KEY, colorScheme);
    } catch {
      // Ignore storage failures
    }
  }, [colorScheme]);

  const setTheme = useCallback((next: ThemeMode) => {
    setThemeState(next);
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  const setColorScheme = useCallback((next: ColorSchemeMode) => {
    setColorSchemeState(next);
  }, []);

  const toggleColorScheme = useCallback(() => {
    setColorSchemeState((prev) =>
      prev === 'cn_red_up' ? 'intl_green_up' : 'cn_red_up',
    );
  }, []);

  const palette = useMemo<MarketColorPalette>(() => {
    if (colorScheme === 'cn_red_up') {
      return {
        upColor: '#ef4444',
        downColor: '#22c55e',
        upVolumeColor: 'rgba(239, 68, 68, 0.45)',
        downVolumeColor: 'rgba(34, 197, 94, 0.45)',
        upTextClass: 'text-red-500 dark:text-red-400',
        downTextClass: 'text-emerald-600 dark:text-emerald-400',
        upBadgeClass:
          'bg-red-500/15 text-red-600 dark:text-red-300 border border-red-500/30',
        downBadgeClass:
          'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30',
        label: '红涨绿跌',
      };
    }
    return {
      upColor: '#22c55e',
      downColor: '#ef4444',
      upVolumeColor: 'rgba(34, 197, 94, 0.45)',
      downVolumeColor: 'rgba(239, 68, 68, 0.45)',
      upTextClass: 'text-emerald-600 dark:text-emerald-400',
      downTextClass: 'text-red-500 dark:text-red-400',
      upBadgeClass:
        'bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30',
      downBadgeClass:
        'bg-red-500/15 text-red-600 dark:text-red-300 border border-red-500/30',
      label: '绿涨红跌',
    };
  }, [colorScheme]);

  const value = useMemo<PreferencesContextValue>(
    () => ({
      theme,
      setTheme,
      toggleTheme,
      colorScheme,
      setColorScheme,
      toggleColorScheme,
      palette,
    }),
    [theme, setTheme, toggleTheme, colorScheme, setColorScheme, toggleColorScheme, palette],
  );

  return (
    <PreferencesContext.Provider value={value}>{children}</PreferencesContext.Provider>
  );
}

export function usePreferences(): PreferencesContextValue {
  const ctx = useContext(PreferencesContext);
  if (!ctx) {
    throw new Error('usePreferences must be used within PreferencesProvider');
  }
  return ctx;
}
