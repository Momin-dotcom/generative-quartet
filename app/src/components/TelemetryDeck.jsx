import React from 'react';
import { CheckCircle2, ShieldCheck, X } from 'lucide-react';

export default function TelemetryDeck({ checks, models, onClose }) {
  if (!checks) return null;

  const items = [
    {
      code: 'SEC 3.6 · CHECK A',
      title: 'MAE Patch & Masked Loss Invariant',
      passed: checks.mae?.passed,
      stat: checks.mae?.masked_patches,
      mode: models?.mae?.mode_label,
      detail: checks.mae?.detail,
    },
    {
      code: 'SEC 3.6 · CHECK B',
      title: 'VAE Closed-Form KL Non-Negativity',
      passed: checks.vae?.passed,
      stat: `KL(0,0) = ${checks.vae?.kl_at_origin}`,
      mode: models?.vae?.mode_label,
      detail: checks.vae?.detail,
    },
    {
      code: 'SEC 3.6 · CHECK C',
      title: 'DDPM Terminal Signal Decay ᾱ_T',
      passed: checks.ddpm?.passed,
      stat: `ᾱ_1000 = ${checks.ddpm?.alpha_bar_T}`,
      mode: models?.ddpm?.mode_label,
      detail: checks.ddpm?.detail,
    },
    {
      code: 'SEC 3.6 · CHECK D',
      title: 'RAG Unit L2 Norms & Chunk Bound',
      passed: checks.rag?.passed,
      stat: `${checks.rag?.indexed_chunks?.toLocaleString()} chunks · ||e||₂ = ${checks.rag?.embedding_norm?.mean}`,
      mode: models?.rag?.mode_label,
      detail: checks.rag?.detail,
    },
  ];

  return (
    <section className="ledger-drawer" aria-label="Section 3.6 Correctness Ledger">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <ShieldCheck size={16} color="var(--status-ok)" />
          <span className="font-mono-tech" style={{ fontSize: 11.5, fontWeight: 700, letterSpacing: '0.08em' }}>
            ASSIGNMENT SECTION 3.6 — LIVE MATHEMATICAL CORRECTNESS ASSERTIONS
          </span>
        </div>
        <button type="button" className="btn-tactile compact" onClick={onClose}>
          <X size={13} /> CLOSE LEDGER
        </button>
      </div>

      <div className="ledger-grid">
        {items.map((it) => (
          <div key={it.code} className="ledger-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="panel-code">{it.code}</span>
              <span
                className="font-mono-tech"
                style={{
                  fontSize: 10,
                  color: it.passed ? 'var(--status-ok)' : 'var(--status-warn)',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 4,
                  fontWeight: 700,
                }}
              >
                <CheckCircle2 size={12} /> {it.passed ? 'VERIFIED' : 'CHECK'}
              </span>
            </div>
            <div style={{ fontWeight: 600, fontSize: 13.5, marginTop: 4 }}>{it.title}</div>
            <div
              className="font-mono-tech"
              style={{
                fontSize: 11.5,
                color: 'var(--accent)',
                marginTop: 5,
                padding: '3px 6px',
                background: 'var(--bg-elevated)',
                border: '1px solid var(--rule-subtle)',
              }}
            >
              {it.stat}
            </div>
            <p style={{ fontSize: 11.5, color: 'var(--ink-secondary)', margin: '7px 0 4px', lineHeight: 1.45 }}>
              {it.detail}
            </p>
            <div className="font-mono-tech" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
              ENGINE: {it.mode}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
