import React, { useEffect, useRef, useState } from 'react';
import { ArrowLeftRight, Dices, Pause, Play, RotateCcw, Sliders } from 'lucide-react';
import { api } from '../utils/api';

export default function VaeScriptorium({ bootstrap }) {
  const characters = bootstrap?.uhat_characters || [];

  // Morph & Latent state
  const [charA, setCharA] = useState(0);   // alif
  const [charB, setCharB] = useState(29);  // sheen
  const [sampleA, setSampleA] = useState(0);
  const [sampleB, setSampleB] = useState(0);
  const [tSlider, setTSlider] = useState(0.5);
  const [morphData, setMorphData] = useState(null);
  const [customSculpt, setCustomSculpt] = useState(null);
  const [zVector, setZVector] = useState(Array(16).fill(0));
  const [autoSweep, setAutoSweep] = useState(false);
  const [smoothInk, setSmoothInk] = useState(false);

  // Random Prior Sampling state
  const [sampleCount, setSampleCount] = useState(16);
  const [temperature, setTemperature] = useState(0.92);
  const [priorData, setPriorData] = useState(null);
  const [loadingPrior, setLoadingPrior] = useState(false);
  const [loadingMorph, setLoadingMorph] = useState(false);

  const sweepDirRef = useRef(1);
  const debounceRef = useRef(null);

  const fetchInterpolation = async (opts = {}) => {
    setLoadingMorph(true);
    try {
      const payload = {
        char_a: opts.char_a ?? charA,
        char_b: opts.char_b ?? charB,
        sample_a: opts.sample_a ?? sampleA,
        sample_b: opts.sample_b ?? sampleB,
        steps: 10,
        t_focus: opts.t_focus ?? tSlider,
      };
      const res = await api.vaeInterpolate(payload);
      setMorphData(res);
      setCustomSculpt(null);
      if (res?.focus?.z) {
        setZVector(res.focus.z);
      }
    } catch (err) {
      console.error('VAE interpolate error:', err);
    } finally {
      setLoadingMorph(false);
    }
  };

  const fetchPriorSamples = async (cnt = sampleCount, temp = temperature) => {
    setLoadingPrior(true);
    try {
      const res = await api.vaeSample({ count: cnt, temperature: temp });
      setPriorData(res);
    } catch (err) {
      console.error('VAE sample error:', err);
    } finally {
      setLoadingPrior(false);
    }
  };

  useEffect(() => {
    fetchInterpolation({ char_a: 0, char_b: 29, t_focus: 0.5 });
    fetchPriorSamples(16, 0.92);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Continuous slider scrubbing with lightweight debounce to backend decode
  const handleSliderChange = (nextT) => {
    const val = Number(nextT);
    setTSlider(val);
    setCustomSculpt(null);

    if (morphData?.anchor_a?.mu && morphData?.anchor_b?.mu) {
      const blended = morphData.anchor_a.mu.map(
        (ma, i) => Number(((1 - val) * ma + val * morphData.anchor_b.mu[i]).toFixed(3))
      );
      setZVector(blended);
    }

    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => {
      fetchInterpolation({ t_focus: val });
    }, 55);
  };

  // Auto-oscillating geodesic sweep
  useEffect(() => {
    if (!autoSweep) return undefined;
    const timer = setInterval(() => {
      setTSlider((prev) => {
        let next = prev + sweepDirRef.current * 0.05;
        if (next >= 1) {
          next = 1;
          sweepDirRef.current = -1;
        } else if (next <= 0) {
          next = 0;
          sweepDirRef.current = 1;
        }
        const rounded = Number(next.toFixed(2));
        api
          .vaeInterpolate({
            char_a: charA,
            char_b: charB,
            sample_a: sampleA,
            sample_b: sampleB,
            steps: 10,
            t_focus: rounded,
          })
          .then((res) => {
            setMorphData(res);
            setCustomSculpt(null);
            if (res?.focus?.z) setZVector(res.focus.z);
          })
          .catch(() => {});
        return rounded;
      });
    }, 150);
    return () => clearInterval(timer);
  }, [autoSweep, charA, charB, sampleA, sampleB]);

  // Direct manual perturbation of any 16-D latent coordinate z_j
  const handleFaderChange = (dimIdx, rawVal) => {
    setAutoSweep(false);
    const val = Number(rawVal);
    const nextZ = [...zVector];
    nextZ[dimIdx] = val;
    setZVector(nextZ);

    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(async () => {
      try {
        const res = await api.vaeDecode(nextZ);
        setCustomSculpt(res);
      } catch (err) {
        console.error('Custom z decode error:', err);
      }
    }, 45);
  };

  const activeFocusImage = customSculpt?.image || morphData?.focus?.image;

  return (
    <div>
      <div className="vae-layout">
        {/* LEFT BENCH: Character Interpolation & 16-D Latent Equalizer */}
        <section className="lab-panel elevated">
          <div className="panel-header">
            <h3 className="panel-title">Latent Interpolation &amp; 16-D Controls</h3>
            <div style={{ display: 'flex', gap: 6 }}>
              <button
                type="button"
                className={`btn-tactile compact ${smoothInk ? 'selected' : ''}`}
                onClick={() => setSmoothInk((v) => !v)}
              >
                {smoothInk ? 'CALLIGRAPHIC INK' : '28×28 PIXEL RAW'}
              </button>
              <button
                type="button"
                className="btn-tactile compact"
                onClick={() => {
                  const nextA = charB;
                  const nextB = charA;
                  setCharA(nextA);
                  setCharB(nextB);
                  fetchInterpolation({ char_a: nextA, char_b: nextB });
                }}
                title="Swap Anchor A and Anchor B"
              >
                <ArrowLeftRight size={12} /> SWAP A↔B
              </button>
            </div>
          </div>

          {/* Anchor Character Selectors */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 12,
              marginBottom: 14,
            }}
          >
            {/* Anchor A Picker */}
            <div style={{ padding: 10, border: '1px solid var(--rule-hairline)', background: 'var(--bg-panel)' }}>
              <div className="font-mono-tech" style={{ fontSize: 10, color: 'var(--ink-muted)', marginBottom: 5 }}>
                ANCHOR A · ORIGIN μ_A (t = 0.00)
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <select
                  value={charA}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setCharA(v);
                    setSampleA(0);
                    fetchInterpolation({ char_a: v, sample_a: 0 });
                  }}
                  aria-label="Select first Urdu character"
                  style={{
                    flex: 1,
                    padding: '6px 8px',
                    border: '1px solid var(--rule-strong)',
                    background: 'var(--bg-elevated)',
                    color: 'var(--ink-primary)',
                    fontFamily: 'JetBrains Mono, monospace',
                    fontSize: 12,
                  }}
                >
                  {characters.map((c) => (
                    <option key={c.index} value={c.index}>
                      {c.glyph} — {c.name} ({c.ipa})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn-tactile compact"
                  onClick={() => {
                    const nextS = sampleA + 1;
                    setSampleA(nextS);
                    fetchInterpolation({ sample_a: nextS });
                  }}
                  title="Cycle handwritten writer specimen for Anchor A"
                >
                  WRITER #{(morphData?.anchor_a?.sample_index ?? 0) + 1}
                </button>
              </div>
            </div>

            {/* Anchor B Picker */}
            <div style={{ padding: 10, border: '1px solid var(--rule-hairline)', background: 'var(--bg-panel)' }}>
              <div className="font-mono-tech" style={{ fontSize: 10, color: 'var(--ink-muted)', marginBottom: 5 }}>
                ANCHOR B · TARGET μ_B (t = 1.00)
              </div>
              <div style={{ display: 'flex', gap: 6 }}>
                <select
                  value={charB}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    setCharB(v);
                    setSampleB(0);
                    fetchInterpolation({ char_b: v, sample_b: 0 });
                  }}
                  aria-label="Select second Urdu character"
                  style={{
                    flex: 1,
                    padding: '6px 8px',
                    border: '1px solid var(--rule-strong)',
                    background: 'var(--bg-elevated)',
                    color: 'var(--ink-primary)',
                    fontFamily: 'JetBrains Mono, monospace',
                    fontSize: 12,
                  }}
                >
                  {characters.map((c) => (
                    <option key={c.index} value={c.index}>
                      {c.glyph} — {c.name} ({c.ipa})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn-tactile compact"
                  onClick={() => {
                    const nextS = sampleB + 1;
                    setSampleB(nextS);
                    fetchInterpolation({ sample_b: nextS });
                  }}
                  title="Cycle handwritten writer specimen for Anchor B"
                >
                  WRITER #{(morphData?.anchor_b?.sample_index ?? 0) + 1}
                </button>
              </div>
            </div>
          </div>

          {/* Three-Stage Morph Arena */}
          <div className="morph-arena">
            {/* Anchor A Card */}
            <div className="anchor-card">
              <div className="font-mono-tech" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
                t = 0.00 · {morphData?.anchor_a?.character?.name || 'alif'}
              </div>
              <div className={`ink-specimen-box ${smoothInk ? 'smooth' : ''}`}>
                {morphData && <img src={morphData.anchor_a.original} alt="Anchor A original" />}
              </div>
              <div className="font-urdu" style={{ fontSize: 22 }}>
                {morphData?.anchor_a?.character?.glyph}
              </div>
            </div>

            {/* Center Live Interpolated Decoder Output */}
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10 }}>
              <div className="font-mono-tech" style={{ fontSize: 11, color: 'var(--accent)', fontWeight: 700 }}>
                {customSculpt
                  ? `CUSTOM 16-D VECTOR (∥z∥₂ = ${customSculpt.norm})`
                  : `DECODED p_θ(x | z(${tSlider.toFixed(2)}))`}
              </div>

              <div className={`ink-specimen-box large ${smoothInk ? 'smooth' : ''}`}>
                {activeFocusImage && <img src={activeFocusImage} alt="Decoded latent morph" />}
              </div>

              {/* Tactile Interpolation Slider + Auto-Sweep */}
              <div style={{ width: '100%', maxWidth: 360 }}>
                <div
                  className="font-mono-tech"
                  style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10.5, marginBottom: 4 }}
                >
                  <span>0.00 ({morphData?.anchor_a?.character?.glyph})</span>
                  <span>SLIDER t = {tSlider.toFixed(2)}</span>
                  <span>1.00 ({morphData?.anchor_b?.character?.glyph})</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={tSlider}
                  onChange={(e) => handleSliderChange(e.target.value)}
                  className="vernier-slider"
                  aria-label="Character interpolation slider"
                />
                <div style={{ display: 'flex', justifyContent: 'center', gap: 8, marginTop: 9 }}>
                  <button
                    type="button"
                    className={`btn-tactile compact ${autoSweep ? 'selected' : ''}`}
                    onClick={() => setAutoSweep((v) => !v)}
                  >
                    {autoSweep ? <Pause size={11} /> : <Play size={11} />}
                    {autoSweep ? 'STOP SWEEP' : 'AUTO-MORPH'}
                  </button>
                  {customSculpt && (
                    <button
                      type="button"
                      className="btn-tactile compact"
                      onClick={() => handleSliderChange(tSlider)}
                    >
                      <RotateCcw size={11} /> SNAP BACK TO LINE
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Anchor B Card */}
            <div className="anchor-card">
              <div className="font-mono-tech" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
                t = 1.00 · {morphData?.anchor_b?.character?.name || 'sheen'}
              </div>
              <div className={`ink-specimen-box ${smoothInk ? 'smooth' : ''}`}>
                {morphData && <img src={morphData.anchor_b.original} alt="Anchor B original" />}
              </div>
              <div className="font-urdu" style={{ fontSize: 22 }}>
                {morphData?.anchor_b?.character?.glyph}
              </div>
            </div>
          </div>

          {/* 10-Step Linear Interpolation Filmstrip (Section B.4c) */}
          <div style={{ marginTop: 14 }}>
            <div className="filmstrip-10">
              {(morphData?.strip || []).map((frame) => {
                const isClose = !customSculpt && Math.abs(frame.t - tSlider) < 0.056;
                return (
                  <button
                    key={frame.step}
                    type="button"
                    className={`film-frame ${isClose ? 'active' : ''}`}
                    onClick={() => {
                      setAutoSweep(false);
                      handleSliderChange(frame.t);
                    }}
                  >
                    <img
                      src={frame.image}
                      alt={`Morph step ${frame.step}`}
                      style={{ imageRendering: smoothInk ? 'auto' : 'pixelated' }}
                    />
                    <span className="film-t">{frame.t.toFixed(2)}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 16-Band Interactive Latent Equalizer */}
          <div style={{ marginTop: 16 }}>
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                marginBottom: 6,
                flexWrap: 'wrap',
              }}
            >
              <span
                className="font-mono-tech"
                style={{ fontSize: 10.5, color: 'var(--ink-secondary)', display: 'inline-flex', alignItems: 'center', gap: 6 }}
              >
                <Sliders size={12} color="var(--accent)" />
                z₁–z₁₆
              </span>
              <button
                type="button"
                className="btn-tactile compact"
                onClick={() => {
                  const zeros = Array(16).fill(0);
                  setZVector(zeros);
                  api.vaeDecode(zeros).then(setCustomSculpt);
                }}
              >
                ZERO ORIGIN (z = 0)
              </button>
            </div>

            <div className="latent-eq-grid">
              {zVector.map((val, idx) => (
                <div key={idx} className="fader-col">
                  <span className="fader-idx">z{idx + 1}</span>
                  <div className="fader-track-wrap">
                    <input
                      type="range"
                      min={-3.2}
                      max={3.2}
                      step={0.05}
                      value={val}
                      onChange={(e) => handleFaderChange(idx, e.target.value)}
                      className="fader-vertical"
                      aria-label={`Latent dimension z${idx + 1}`}
                    />
                  </div>
                  <span className="fader-val">{Number(val).toFixed(1)}</span>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* RIGHT BENCH: Prior Sampling z ~ N(0, I) */}
        <aside className="lab-panel">
          <div className="panel-header">
            <h3 className="panel-title">Random Samples z ~ N(0, I)</h3>
            <button
              type="button"
              className="btn-tactile primary"
              disabled={loadingPrior}
              onClick={() => fetchPriorSamples(sampleCount, temperature)}
            >
              <Dices size={14} /> NEW RANDOM CHARACTERS
            </button>
          </div>

          {/* Grid Density & Temperature Controls */}
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 12,
              padding: '9px 11px',
              background: 'var(--bg-elevated)',
              border: '1px solid var(--rule-subtle)',
              marginBottom: 12,
              flexWrap: 'wrap',
            }}
          >
            <div style={{ display: 'flex', gap: 5 }}>
              <button
                type="button"
                className={`btn-tactile compact ${sampleCount === 16 ? 'selected' : ''}`}
                onClick={() => {
                  setSampleCount(16);
                  fetchPriorSamples(16, temperature);
                }}
              >
                16 GRID (4×4)
              </button>
              <button
                type="button"
                className={`btn-tactile compact ${sampleCount === 64 ? 'selected' : ''}`}
                onClick={() => {
                  setSampleCount(64);
                  fetchPriorSamples(64, temperature);
                }}
              >
                64 MONOGRAPH (8×8)
              </button>
            </div>

            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flex: 1, minWidth: 150 }}>
              <span className="font-mono-tech" style={{ fontSize: 10.5, whiteSpace: 'nowrap' }}>
                τ = {temperature.toFixed(2)}
              </span>
              <input
                type="range"
                min={0.35}
                max={1.6}
                step={0.05}
                value={temperature}
                onChange={(e) => {
                  const t = Number(e.target.value);
                  setTemperature(t);
                }}
                onPointerUp={() => fetchPriorSamples(sampleCount, temperature)}
                className="vernier-slider"
                aria-label="Prior sampling temperature"
              />
            </div>
          </div>

          {/* Decoded Sample Grid */}
          <div className={`prior-sample-grid ${sampleCount === 64 ? 'dense-64' : ''}`}>
            {(priorData?.samples || []).map((s) => (
              <div
                key={s.id}
                className="prior-cell"
                title={`Sample #${s.id + 1} · ||z||₂ = ${s.norm}`}
              >
                <img
                  src={s.image}
                  alt={`VAE random sample ${s.id + 1}`}
                  style={{ imageRendering: smoothInk ? 'auto' : 'pixelated' }}
                />
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
}
