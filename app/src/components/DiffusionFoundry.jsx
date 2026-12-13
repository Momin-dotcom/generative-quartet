import React, { useEffect, useMemo, useState } from 'react';
import { Play, Search, Sparkles, Wand2 } from 'lucide-react';
import { api } from '../utils/api';

function NoiseScheduleChart({ curve, activeT }) {
  if (!curve?.length) return null;
  const W = 540;
  const H = 132;
  const padL = 36;
  const padR = 14;
  const padT = 14;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xOf = (t) => padL + (t / 999) * plotW;
  const yOf = (v) => padT + (1 - v) * plotH;

  const alphaBarPath = curve
    .map((pt, i) => `${i === 0 ? 'M' : 'L'}${xOf(pt.t).toFixed(1)},${yOf(pt.alpha_bar).toFixed(1)}`)
    .join(' ');
  const signalPath = curve
    .map((pt, i) => `${i === 0 ? 'M' : 'L'}${xOf(pt.t).toFixed(1)},${yOf(pt.signal_scale).toFixed(1)}`)
    .join(' ');
  const noisePath = curve
    .map((pt, i) => `${i === 0 ? 'M' : 'L'}${xOf(pt.t).toFixed(1)},${yOf(pt.noise_scale).toFixed(1)}`)
    .join(' ');

  const markerX = xOf(activeT);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      style={{ width: '100%', height: 'auto', display: 'block', background: 'var(--bg-panel)', border: '1px solid var(--rule-subtle)' }}
      role="img"
      aria-label="DDPM noise schedule curve"
    >
      {/* Horizontal grid lines */}
      {[0, 0.5, 1].map((v) => (
        <g key={v}>
          <line
            x1={padL}
            y1={yOf(v)}
            x2={W - padR}
            y2={yOf(v)}
            stroke="var(--rule-hairline)"
            strokeDasharray="2 3"
          />
          <text
            x={padL - 5}
            y={yOf(v) + 3}
            textAnchor="end"
            fill="var(--ink-muted)"
            fontSize="9"
            fontFamily="JetBrains Mono, monospace"
          >
            {v.toFixed(1)}
          </text>
        </g>
      ))}

      {/* Curves */}
      <path d={alphaBarPath} fill="none" stroke="var(--accent)" strokeWidth="2.2" />
      <path d={signalPath} fill="none" stroke="var(--status-ok)" strokeWidth="1.5" strokeDasharray="4 2" />
      <path d={noisePath} fill="none" stroke="var(--ink-muted)" strokeWidth="1.5" />

      {/* Active timestep cursor */}
      <line x1={markerX} y1={padT} x2={markerX} y2={H - padB} stroke="var(--rule-strong)" strokeWidth="1.4" />
      <circle cx={markerX} cy={padT + 4} r="3" fill="var(--accent)" />

      {/* Timestep ticks */}
      {[0, 250, 500, 750, 999].map((t) => (
        <text
          key={t}
          x={xOf(t)}
          y={H - 7}
          textAnchor="middle"
          fill="var(--ink-secondary)"
          fontSize="9"
          fontFamily="JetBrains Mono, monospace"
        >
          t={t}
        </text>
      ))}
    </svg>
  );
}

export default function DiffusionFoundry({ bootstrap }) {
  const characters = bootstrap?.uhat_characters || [];
  const curve = bootstrap?.ddpm_curve || [];

  const [selectedChar, setSelectedChar] = useState(29); // sheen (ش)
  const [searchQuery, setSearchQuery] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // Reverse Markov playback & inspection state
  const [focusedSampleIdx, setFocusedSampleIdx] = useState(0);
  const [stageIndex, setStageIndex] = useState(5); // 0->t=999 ... 5->t=0
  const [animating, setAnimating] = useState(false);
  const [smoothInk, setSmoothInk] = useState(false);

  const filteredChars = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return characters;
    return characters.filter(
      (c) =>
        c.name.toLowerCase().includes(q) ||
        c.glyph.includes(q) ||
        c.family.toLowerCase().includes(q)
    );
  }, [characters, searchQuery]);

  const triggerDenoisingPlayback = () => {
    setAnimating(true);
    setStageIndex(0);
  };

  useEffect(() => {
    if (!animating) return undefined;
    const timer = setInterval(() => {
      setStageIndex((prev) => {
        if (prev >= 5) {
          setAnimating(false);
          return 5;
        }
        return prev + 1;
      });
    }, 240);
    return () => clearInterval(timer);
  }, [animating]);

  const generateEightSamples = async (charIdx = selectedChar) => {
    setLoading(true);
    try {
      const data = await api.ddpmGenerate({ char_index: charIdx, count: 8 });
      setResult(data);
      setFocusedSampleIdx(0);
      triggerDenoisingPlayback();
    } catch (err) {
      console.error('DDPM generate error:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    generateEightSamples(29);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const timesteps = result?.snapshot_timesteps || [999, 750, 500, 250, 100, 0];
  const activeTimestep = timesteps[stageIndex] ?? 0;
  const focusedSample = result?.samples?.[focusedSampleIdx] || null;

  return (
    <div>
      <div className="ddpm-layout">
        {/* LEFT COLUMN: 40-Key Calligraphic Urdu Typesetter Matrix */}
        <aside className="lab-panel">
          <div className="panel-header">
            <h3 className="panel-title">Urdu Characters</h3>
            <span className="font-mono-tech" style={{ fontSize: 11, color: 'var(--accent)', fontWeight: 700 }}>
              {filteredChars.length}/40
            </span>
          </div>

          {/* Search input */}
          <div style={{ position: 'relative', marginBottom: 10 }}>
            <Search
              size={13}
              style={{ position: 'absolute', left: 10, top: '50%', transform: 'translateY(-50%)', color: 'var(--ink-muted)' }}
            />
            <input
              type="text"
              placeholder="Filter character (e.g. sheen, qaaf, bowl, ش)..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{
                width: '100%',
                padding: '7px 10px 7px 30px',
                border: '1px solid var(--rule-hairline)',
                background: 'var(--bg-elevated)',
                color: 'var(--ink-primary)',
                fontFamily: 'JetBrains Mono, monospace',
                fontSize: 11.5,
              }}
            />
          </div>

          {/* 40-Key Calligraphic Grid */}
          <div className="urdu-keyboard-40">
            {filteredChars.map((ch) => (
              <button
                key={ch.index}
                type="button"
                className={`urdu-key ${selectedChar === ch.index ? 'active' : ''}`}
                onClick={() => {
                  setSelectedChar(ch.index);
                  generateEightSamples(ch.index);
                }}
                title={`${ch.name} (${ch.urdu_name}) — ${ch.ipa}`}
              >
                <span className="urdu-key-glyph">{ch.glyph}</span>
                <span className="urdu-key-latin">{ch.name}</span>
              </button>
            ))}
          </div>
        </aside>

        {/* RIGHT BENCH: 8 Generated Samples & Reverse Denoising Time-Machine */}
        <section className="lab-panel elevated">
          <div className="panel-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
              <div
                className="font-urdu"
                style={{
                  fontSize: 38,
                  width: 60,
                  height: 60,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  border: '1px solid var(--rule-strong)',
                  background: 'var(--bg-panel)',
                }}
              >
                {result?.character?.glyph || 'ش'}
              </div>
              <div>
                <h3 className="panel-title" style={{ fontSize: 18 }}>
                  8 Samples — {result?.character?.name || 'sheen'} ({result?.character?.urdu_name})
                </h3>
              </div>
            </div>

            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button
                type="button"
                className={`btn-tactile compact ${smoothInk ? 'selected' : ''}`}
                onClick={() => setSmoothInk((v) => !v)}
              >
                {smoothInk ? 'SMOOTH INK' : '28×28 PIXELS'}
              </button>
              <button
                type="button"
                className="btn-tactile"
                onClick={triggerDenoisingPlayback}
                disabled={!result || animating}
              >
                <Play size={13} /> REPLAY t:999→0
              </button>
              <button
                type="button"
                className="btn-tactile primary"
                disabled={loading}
                onClick={() => generateEightSamples(selectedChar)}
              >
                <Wand2 size={14} /> GENERATE 8 NEW SAMPLES
              </button>
            </div>
          </div>

          {/* Reverse Markov Time-Scrubber Bar */}
          <div
            style={{
              padding: '10px 12px',
              background: 'var(--bg-panel)',
              border: '1px solid var(--rule-subtle)',
              marginBottom: 14,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 14,
              flexWrap: 'wrap',
            }}
          >
            <span className="font-mono-tech" style={{ fontSize: 11, fontWeight: 600 }}>
              REVERSE MARKOV STATE:{' '}
              <span style={{ color: 'var(--accent)' }}>
                t = {activeTimestep} {activeTimestep === 0 ? '(CLEAN x₀)' : activeTimestep === 999 ? '(PURE NOISE x_T)' : '(DENOISING)'}
              </span>
            </span>
            <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap' }}>
              {timesteps.map((tVal, idx) => (
                <button
                  key={tVal}
                  type="button"
                  className={`btn-tactile compact ${stageIndex === idx ? 'selected' : ''}`}
                  onClick={() => {
                    setAnimating(false);
                    setStageIndex(idx);
                  }}
                >
                  t={tVal}
                </button>
              ))}
            </div>
          </div>

          {/* 8-Sample Calligraphic Specimen Plate (4x2) */}
          <div className="ddpm-specimen-8">
            {(result?.samples || []).map((samp, idx) => {
              const frameImg = samp.trajectory?.[stageIndex]?.image || samp.image;
              return (
                <div
                  key={samp.id}
                  className={`ddpm-plate ${focusedSampleIdx === idx ? 'focused' : ''}`}
                  onClick={() => setFocusedSampleIdx(idx)}
                >
                  <div
                    className="font-mono-tech"
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      fontSize: 10,
                      color: 'var(--ink-muted)',
                      marginBottom: 5,
                    }}
                  >
                    <span>#{samp.id}</span>
                  </div>
                  <div className="ddpm-canvas-wrap">
                    <img
                      src={frameImg}
                      alt={`Generated Urdu sample ${samp.id}`}
                      style={{ imageRendering: smoothInk ? 'auto' : 'pixelated' }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Focused Sample 6-Step Denoising Trajectory (Section C.5) + Schedule Curve */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'minmax(0, 1.15fr) minmax(0, 0.95fr)',
              gap: 14,
              marginTop: 18,
              paddingTop: 14,
              borderTop: '1px solid var(--rule-hairline)',
            }}
          >
            {/* 6-Frame Denoising Strip */}
            <div>
              <div className="font-mono-tech" style={{ fontSize: 10.5, color: 'var(--ink-secondary)', marginBottom: 8 }}>
                <Sparkles size={12} style={{ verticalAlign: 'middle', marginRight: 5 }} color="var(--accent)" />
                Sample #{(focusedSample?.id ?? 1)} Denoising (t = 999 → 0)
              </div>
              <div className="trajectory-strip-6">
                {(focusedSample?.trajectory || []).map((tr, idx) => (
                  <div
                    key={tr.t}
                    className={`film-frame ${stageIndex === idx ? 'active' : ''}`}
                    onClick={() => {
                      setAnimating(false);
                      setStageIndex(idx);
                    }}
                  >
                    <img
                      src={tr.image}
                      alt={`t=${tr.t}`}
                      style={{ imageRendering: smoothInk ? 'auto' : 'pixelated' }}
                    />
                    <span className="film-t">t={tr.t}</span>
                  </div>
                ))}
              </div>
            </div>

            {/* Schedule Phase Plot */}
            <div>
              <div
                className="font-mono-tech"
                style={{
                  fontSize: 10,
                  color: 'var(--ink-secondary)',
                  marginBottom: 6,
                  display: 'flex',
                  justifyContent: 'space-between',
                }}
              >
                <span>NOISE SCHEDULE (β_t: 10⁻⁴ → 0.02)</span>
                <span>
                  <strong style={{ color: 'var(--accent)' }}>— ᾱ_t</strong> ·{' '}
                  <strong style={{ color: 'var(--status-ok)' }}>-- √ᾱ_t</strong> · — √(1−ᾱ_t)
                </span>
              </div>
              <NoiseScheduleChart curve={curve} activeT={activeTimestep} />
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
