import {
  Activity,
  CandlestickChart,
  FlaskConical,
  History,
  LogOut,
  Moon,
  Radar,
  Settings,
  Sun,
} from 'lucide-react';
import type { ReactNode } from 'react';
import { NavLink } from 'react-router-dom';

import { useAuth } from '../../stores/auth';
import { usePreferences } from '../../stores/preferences';
import { LoginOverlay } from './LoginOverlay';

interface NavItem {
  to: string;
  label: string;
  shortLabel: string;
  icon: typeof CandlestickChart;
  end?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { to: '/', label: '单股工作台', shortLabel: '工作台', icon: CandlestickChart, end: true },
  { to: '/history', label: '历史复盘', shortLabel: '复盘', icon: History },
  { to: '/scanner', label: '全市场批扫', shortLabel: '批扫', icon: Radar },
  { to: '/backtest', label: '历史回测', shortLabel: '回测', icon: FlaskConical },
  { to: '/settings', label: '系统设置', shortLabel: '设置', icon: Settings },
];

export function AppShell({ children }: { children: ReactNode }) {
  const { theme, toggleTheme, colorScheme, toggleColorScheme, palette } = usePreferences();
  const { status, loading, logout } = useAuth();

  const needsLogin = !loading && Boolean(status?.auth_required && !status?.authenticated);

  return (
    <div className="flex min-h-screen flex-col overflow-x-clip bg-[var(--bg-app)] text-[var(--text-primary)] lg:flex-row">
      {/* Desktop left navigation sidebar */}
      <aside className="hidden w-56 shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-panel)] lg:flex">
        <div className="flex h-14 items-center gap-2.5 border-b border-[var(--border-subtle)] px-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/15 text-sky-500">
            <Activity className="h-4.5 w-4.5" />
          </div>
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold tracking-tight">PA Agent</div>
            <div className="truncate text-[11px] text-[var(--text-muted)]">
              Price Action Web
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3" aria-label="主导航">
          {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
            <NavLink
              key={to}
              to={to}
              end={end}
              className={({ isActive }) =>
                [
                  'flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm font-medium transition',
                  isActive
                    ? 'bg-sky-500/15 text-sky-600 dark:text-sky-300'
                    : 'text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]',
                ].join(' ')
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-[var(--border-subtle)] p-3 text-[11px] text-[var(--text-muted)]">
          Al Brooks 价格行为工作台
        </div>
      </aside>

      {/* Right main column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Global top bar */}
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-2 border-b border-[var(--border-subtle)] bg-[var(--bg-panel)]/95 px-3 backdrop-blur lg:gap-3 lg:px-5">
          <div className="flex min-w-0 shrink-0 items-center gap-2 lg:hidden">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-sky-500/15 text-sky-600 dark:text-sky-400">
              <Activity className="h-4 w-4" />
            </div>
            <span className="truncate text-sm font-semibold">PA Agent</span>
          </div>

          <div className="hidden text-xs text-[var(--text-muted)] lg:block">
            单用户私有工作台 · 实时 K 线与两阶段价格行为决策
          </div>

          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
            {/* Up/Down color scheme toggle */}
            <button
              type="button"
              onClick={toggleColorScheme}
              title="切换涨跌配色（红涨绿跌 / 绿涨红跌）"
              aria-label={`切换涨跌配色，当前${colorScheme === 'cn_red_up' ? '红涨绿跌' : '绿涨红跌'}`}
              className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] sm:px-2.5"
            >
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: palette.upColor }}
              />
              <span
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: palette.downColor }}
              />
              <span className="hidden sm:inline">
                {colorScheme === 'cn_red_up' ? '红涨绿跌' : '绿涨红跌'}
              </span>
            </button>

            {/* Dark/Light theme toggle */}
            <button
              type="button"
              onClick={toggleTheme}
              title={theme === 'dark' ? '切换浅色主题' : '切换深色主题'}
              aria-label={theme === 'dark' ? '切换浅色主题' : '切换深色主题'}
              className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] sm:px-2.5"
            >
              {theme === 'dark' ? (
                <>
                  <Sun className="h-3.5 w-3.5 text-amber-400" />
                  <span className="hidden sm:inline">深色</span>
                </>
              ) : (
                <>
                  <Moon className="h-3.5 w-3.5 text-sky-600" />
                  <span className="hidden sm:inline">浅色</span>
                </>
              )}
            </button>

            {status?.auth_required && status.authenticated && (
              <button
                type="button"
                onClick={() => void logout()}
                title="退出登录"
                aria-label="退出登录"
                className="flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:border-red-500/40 hover:text-red-600 sm:px-2.5 dark:hover:text-red-400"
              >
                <LogOut className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">退出</span>
              </button>
            )}
          </div>
        </header>

        {/* Page body */}
        <main className="min-w-0 flex-1 overflow-x-clip p-3 pb-24 lg:p-5 lg:pb-5">{children}</main>
      </div>

      {/* Mobile bottom tab bar */}
      <nav
        aria-label="移动端主导航"
        className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-5 border-t border-[var(--border-subtle)] bg-[var(--bg-panel)]/95 pb-[env(safe-area-inset-bottom)] backdrop-blur lg:hidden"
      >
        {NAV_ITEMS.map(({ to, shortLabel, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              [
                'flex min-h-[52px] flex-col items-center justify-center gap-0.5 py-2 text-[11px] font-medium transition',
                isActive
                  ? 'text-sky-600 dark:text-sky-400'
                  : 'text-[var(--text-muted)] hover:text-[var(--text-primary)]',
              ].join(' ')
            }
          >
            <Icon className="h-4 w-4" />
            <span>{shortLabel}</span>
          </NavLink>
        ))}
      </nav>

      {needsLogin && <LoginOverlay />}
    </div>
  );
}
