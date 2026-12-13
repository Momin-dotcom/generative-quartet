import React, { useEffect, useState } from 'react';
import { Moon, RefreshCw, ShieldCheck, Sun } from 'lucide-react';
import { api } from './utils/api';
import TelemetryDeck from './components/TelemetryDeck';
import MaeOrbitalLab from './components/MaeOrbitalLab';
import VaeScriptorium from './components/VaeScriptorium';
import DiffusionFoundry from './components/DiffusionFoundry';
import RagBiomedicalCodex from './components/RagBiomedicalCodex';

const CHANNELS = [
  { id: 'mae', key: '1', code: 'PART A · EUROSAT', name: 'Masked Autoencoder' },
  { id: 'vae', key: '2', code: 'PART B · UHaT', name: 'Variational Autoencoder' },
  { id: 'ddpm', key: '3', code: 'PART C · UHaT', name: 'Diffusion (DDPM)' },
  { id: 'rag', key: '4', code: 'PART D · BIOASQ', name: 'Biomedical RAG' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('mae');
  const [theme, setTheme] = useState('vellum');
  const [showLedger, setShowLedger] = useState(false);
  const [bootstrap, setBootstrap] = useState(null);
  const [bootError, setBootError] = useState(null);
  const [refreshing, setRefreshing] = useState(false);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    api
      .bootstrap()
      .then((data) => {
        setBootstrap(data);
        setBootError(null);
      })
      .catch((err) => setBootError(err.message));
  }, []);

  useEffect(() => {
    const onKeyDown = (e) => {
      const tag = document.activeElement?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      const found = CHANNELS.find((c) => c.key === e.key);
      if (found) setActiveTab(found.id);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const handleRefreshWeights = async () => {
    setRefreshing(true);
    try {
      const data = await api.refreshCheckpoints();
      setBootstrap(data);
    } catch (err) {
      console.error(err);
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="quartet-shell" data-movement={activeTab}>
      <header className="masthead">
        <div>
          <h1 className="masthead-title">
            The Generative <em>Quartet</em>
          </h1>
        </div>

        <div className="masthead-actions">
          <button
            type="button"
            className={`btn-tactile ${showLedger ? 'primary' : ''}`}
            onClick={() => setShowLedger((v) => !v)}
          >
            <ShieldCheck size={14} /> CHECKS (4/4)
          </button>

          <button
            type="button"
            className="btn-tactile"
            onClick={handleRefreshWeights}
            disabled={refreshing}
          >
            <RefreshCw size={14} /> {refreshing ? 'SYNCING...' : 'SYNC WEIGHTS'}
          </button>

          <button
            type="button"
            className="btn-tactile"
            onClick={() => setTheme((t) => (t === 'vellum' ? 'darkroom' : 'vellum'))}
          >
            {theme === 'vellum' ? <Moon size={14} /> : <Sun size={14} />}
            {theme === 'vellum' ? 'DARK' : 'WHITE'}
          </button>
        </div>
      </header>

      <nav className="channel-deck" role="tablist" aria-label="Generative Quartet Models">
        {CHANNELS.map((ch) => {
          const isActive = activeTab === ch.id;
          return (
            <button
              key={ch.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              className={`channel-tab ${isActive ? 'active' : ''}`}
              onClick={() => setActiveTab(ch.id)}
            >
              <div className="channel-top">
                <span>{ch.code}</span>
                <span className="keycap">{ch.key}</span>
              </div>
              <div className="channel-name">{ch.name}</div>
            </button>
          );
        })}
      </nav>

      {showLedger && (
        <div style={{ paddingTop: 16 }}>
          <TelemetryDeck
            checks={bootstrap?.correctness_checks}
            models={bootstrap?.models}
            onClose={() => setShowLedger(false)}
          />
        </div>
      )}

      <main className="workbench">
        {bootError && (
          <div
            className="lab-panel"
            style={{ borderColor: 'var(--status-alert)', color: 'var(--status-alert)' }}
          >
            <strong>Backend Connection Error:</strong> {bootError}
          </div>
        )}

        {bootstrap && activeTab === 'mae' && <MaeOrbitalLab bootstrap={bootstrap} />}
        {bootstrap && activeTab === 'vae' && <VaeScriptorium bootstrap={bootstrap} />}
        {bootstrap && activeTab === 'ddpm' && <DiffusionFoundry bootstrap={bootstrap} />}
        {bootstrap && activeTab === 'rag' && <RagBiomedicalCodex bootstrap={bootstrap} />}
      </main>
    </div>
  );
}
