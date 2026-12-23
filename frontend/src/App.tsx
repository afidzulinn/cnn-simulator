import { useEffect, useState } from 'react';
import { api } from './api/client';
import { BasicConvLab } from './labs/BasicConvLab';
import { ModernLab } from './labs/ModernLab';
import { PipelineLab } from './labs/PipelineLab';
import { TrainingLab } from './labs/TrainingLab';

type LabId = 'basic' | 'pipeline' | 'training' | 'modern';

const TABS: { id: LabId; num: number; label: string }[] = [
  { id: 'basic', num: 1, label: 'Dasar Konvolusi' },
  { id: 'pipeline', num: 2, label: 'Pipeline Forward' },
  { id: 'training', num: 3, label: 'Training & Backprop' },
  { id: 'modern', num: 4, label: 'Arsitektur Modern' },
];

export function App() {
  const [activeTab, setActiveTab] = useState<LabId>('basic');
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [backendStatus, setBackendStatus] = useState<'checking' | 'ok' | 'offline'>('checking');

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    api
      .health()
      .then(() => setBackendStatus('ok'))
      .catch(() => setBackendStatus('offline'));
  }, []);

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="header-inner">
          <div className="brand">
            <div className="brand-icon">CNN</div>
            <div>
              <h1 className="brand-title">Simulator CNN Interaktif</h1>
              <p className="brand-sub">
                Belajar Convolutional Neural Network dari dasar hingga arsitektur modern
              </p>
            </div>
          </div>

          <div className="header-actions">
            <span
              className={`status-pill ${backendStatus === 'ok' ? 'ok' : backendStatus === 'offline' ? 'offline' : ''}`}
              title="Status koneksi ke mesin komputasi Rust backend"
            >
              <span className="status-dot" />
              {backendStatus === 'ok'
                ? 'Mesin Rust Aktif'
                : backendStatus === 'offline'
                  ? 'Backend Offline'
                  : 'Mengecek Backend...'}
            </span>
            <button
              type="button"
              className="pill-btn sm"
              onClick={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
            >
              {theme === 'light' ? '☾ Mode Gelap' : '☀ Mode Terang'}
            </button>
          </div>
        </div>

        <nav className="tab-bar" aria-label="Tahap belajar CNN">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`tab-btn ${activeTab === t.id ? 'active' : ''}`}
              onClick={() => setActiveTab(t.id)}
            >
              <span className="tab-num">{t.num}</span>
              {t.label}
            </button>
          ))}
        </nav>
      </header>

      <main className="main-container">
        <div hidden={activeTab !== 'basic'}>
          <BasicConvLab isActive={activeTab === 'basic'} />
        </div>
        <div hidden={activeTab !== 'pipeline'}>
          <PipelineLab />
        </div>
        <div hidden={activeTab !== 'training'}>
          <TrainingLab isActive={activeTab === 'training'} />
        </div>
        <div hidden={activeTab !== 'modern'}>
          <ModernLab />
        </div>
      </main>
    </div>
  );
}
