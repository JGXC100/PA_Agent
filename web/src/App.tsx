import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';

import { AppShell } from './components/layout/AppShell';
import { BacktestPage } from './pages/BacktestPage';
import { HistoryPage } from './pages/HistoryPage';
import { ScannerPage } from './pages/ScannerPage';
import { SettingsPage } from './pages/SettingsPage';
import { WorkbenchPage } from './pages/WorkbenchPage';
import { AuthProvider } from './stores/auth';
import { PreferencesProvider } from './stores/preferences';
import { SettingsProvider } from './stores/settings';

export function App() {
  return (
    <PreferencesProvider>
      <AuthProvider>
        <SettingsProvider>
          <BrowserRouter>
            <AppShell>
              <Routes>
                <Route path="/" element={<WorkbenchPage />} />
                <Route path="/history" element={<HistoryPage />} />
                <Route path="/scanner" element={<ScannerPage />} />
                <Route path="/backtest" element={<BacktestPage />} />
                <Route path="/settings" element={<SettingsPage />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </AppShell>
          </BrowserRouter>
        </SettingsProvider>
      </AuthProvider>
    </PreferencesProvider>
  );
}

export default App;
