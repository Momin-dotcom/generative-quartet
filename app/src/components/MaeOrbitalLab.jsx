import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Compass,
  Crosshair,
  Eye,
  Flame,
  Grid,
  Layers,
  RefreshCw,
  Shuffle,
  SlidersHorizontal,
} from 'lucide-react';
import { api } from '../utils/api';

function buildPresetMask(kind) {
  const idx = [];
  if (kind === 'checker') {
    for (let r = 0; r < 8; r += 1) {
      for (let c = 0; c < 8; c += 1) {
        if ((r + c) % 2 === 0) idx.push(r * 8 + c);
      }
    }
    return idx;
  }
  if (kind === 'center') {
    for (let r = 1; r <= 6; r += 1) {
      for (let c = 1; c <= 6; c += 1) {
        idx.push(r * 8 + c);
      }
    }
    return idx;
  }
  if (kind === 'clear') {
    return [];
  }
  return null;
}

export default function MaeOrbitalLab({ bootstrap }) {
  const gallery = bootstrap?.eurosat_gallery || [];
  const classes = bootstrap?.eurosat_classes || [];

  const [classFilter, setClassFilter] = useState(null);
  const [tileInput, setTileInput] = useState('0');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // Interactive visualization modes
  const [showLattice, setShowLattice] = useState(true);
  const [showHeatmap, setShowHeatmap] = useState(false);
  const [showRawDecoder, setShowRawDecoder] = useState(false);
  const [pixelated, setPixelated] = useState(true);
  const [splitCompare, setSplitCompare] = useState(false);
  const [curtainPct, setCurtainPct] = useState(52);
  const [hoverPatch, setHoverPatch] = useState(null);

  // Paint-to-mask drag state
  const paintDragRef = useRef({ active: false, targetMasked: true, workingSet: new Set() });

  const filteredGallery = useMemo(() => {
    if (classFilter === null) return gallery;
    return gallery.filter((g) => g.label_id === classFilter);
  }, [gallery, classFilter]);

  const runInference = async (opts = {}) => {
    setLoading(true);
    try {
      const data = await api.maeReconstruct(opts);
      setResult(data);
      setTileInput(String(data.tile_id));
    } catch (err) {
      console.error('MAE reconstruct error:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const initialTile = gallery[0]?.tile_id ?? 0;
    runInference({ tile_id: initialTile, mask_ratio: 0.75, seed: 42 });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const maskedSet = useMemo(() => new Set(result?.mask_indices || []), [result]);

  const maxMse = useMemo(() => {
    if (!result?.patches?.length) return 0.02;
    return Math.max(0.005, ...result.patches.map((p) => p.mse));
  }, [result]);

  const handlePatchPointerDown = (patchIdx) => {
    if (!result || loading) return;
    const nextState = !maskedSet.has(patchIdx);
    const nextSet = new Set(maskedSet);
    if (nextState) nextSet.add(patchIdx);
    else nextSet.delete(patchIdx);
    paintDragRef.current = { active: true, targetMasked: nextState, workingSet: nextSet };
  };

  const handlePatchPointerEnter = (patchIdx) => {
    setHoverPatch(patchIdx);
    if (!paintDragRef.current.active) return;
    const { targetMasked, workingSet } = paintDragRef.current;
    if (targetMasked) workingSet.add(patchIdx);
    else workingSet.delete(patchIdx);
  };

  const commitPaintDrag = () => {
    if (!paintDragRef.current.active || !result) return;
    paintDragRef.current.active = false;
    runInference({
      tile_id: result.tile_id,
      mask_indices: Array.from(paintDragRef.current.workingSet),
    });
  };

  useEffect(() => {
    const onUp = () => commitPaintDrag();
    window.addEventListener('pointerup', onUp);
    return () => window.removeEventListener('pointerup', onUp);
  });

  const activePatchInfo =
    hoverPatch !== null && result?.patches?.[hoverPatch] ? result.patches[hoverPatch] : null;

  return (
    <div onPointerUp={commitPaintDrag}>
      <div className="mae-grid">
        {/* LEFT COLUMN: Sentinel-2 Tile Selector */}
        <aside className="lab-panel">
          <div className="panel-header">
            <h3 className="panel-title">Test Tiles</h3>
            <button
              type="button"
              className="btn-tactile compact"
              disabled={loading}
              onClick={() => runInference({ class_filter: classFilter, mask_ratio: 0.75 })}
            >
              <Shuffle size={12} /> RANDOM
            </button>
          </div>

          {/* Class Filter Chips */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 12 }}>
            <button
              type="button"
              className={`btn-tactile compact ${classFilter === null ? 'selected' : ''}`}
              onClick={() => setClassFilter(null)}
            >
              ALL (10)
            </button>
            {classes.map((c) => (
              <button
                key={c.id}
                type="button"
                className={`btn-tactile compact ${classFilter === c.id ? 'selected' : ''}`}
                onClick={() => setClassFilter(c.id)}
                title={c.label}
              >
                {c.code}
              </button>
            ))}
          </div>

          {/* Thumbnail Matrix */}
          <div className="tile-gallery-grid">
            {filteredGallery.map((g) => (
              <button
                key={g.tile_id}
                type="button"
                className={`tile-thumb-btn ${result?.tile_id === g.tile_id ? 'active' : ''}`}
                onClick={() => runInference({ tile_id: g.tile_id, mask_ratio: 0.75 })}
                title={`Tile #${g.tile_id} — ${g.class_name}`}
              >
                <img src={g.thumb} alt={g.class_name} />
                <span className="tile-thumb-code">{g.code}</span>
              </button>
            ))}
          </div>

          {/* Direct Tile Index Jump */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const parsed = parseInt(tileInput, 10);
              if (!Number.isNaN(parsed)) {
                runInference({ tile_id: parsed, mask_ratio: 0.75 });
              }
            }}
            style={{ display: 'flex', gap: 6, marginTop: 12 }}
          >
            <input
              type="number"
              min={0}
              max={5399}
              value={tileInput}
              onChange={(e) => setTileInput(e.target.value)}
              className="font-mono-tech"
              aria-label="EuroSAT test tile index"
              style={{
                flex: 1,
                padding: '6px 8px',
                border: '1px solid var(--rule-hairline)',
                background: 'var(--bg-elevated)',
                color: 'var(--ink-primary)',
                fontSize: 12,
              }}
            />
            <button type="submit" className="btn-tactile compact" disabled={loading}>
              LOAD #ID
            </button>
          </form>
        </aside>

        {/* CENTER COLUMN: Interactive 8x8 Patch Triptych & Split Curtain */}
        <section className="lab-panel elevated">
          <div className="panel-header">
            <h3 className="panel-title">
              Tile #{result ? String(result.tile_id).padStart(4, '0') : '----'} · Masked Input, Reconstruction &amp; Original
            </h3>

            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn-tactile primary"
                disabled={loading || !result}
                onClick={() => runInference({ tile_id: result?.tile_id, mask_ratio: 0.75 })}
              >
                <RefreshCw size={13} /> RESAMPLE 75% MASK (48/64)
              </button>
            </div>
          </div>

          {/* Masking Preset & Optical Controls Bar */}
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              gap: 8,
              flexWrap: 'wrap',
              marginBottom: 14,
              padding: '8px 10px',
              background: 'var(--bg-panel)',
              border: '1px solid var(--rule-subtle)',
            }}
          >
            <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', alignItems: 'center' }}>
              <button
                type="button"
                className="btn-tactile compact"
                onClick={() => result && runInference({ tile_id: result.tile_id, mask_ratio: 0.75 })}
              >
                75% (48)
              </button>
              <button
                type="button"
                className="btn-tactile compact"
                onClick={() => result && runInference({ tile_id: result.tile_id, mask_ratio: 0.875 })}
              >
                87.5% (56)
              </button>
              <button
                type="button"
                className="btn-tactile compact"
                onClick={() =>
                  result && runInference({ tile_id: result.tile_id, mask_indices: buildPresetMask('checker') })
                }
              >
                CHECKER (32)
              </button>
              <button
                type="button"
                className="btn-tactile compact"
                onClick={() =>
                  result && runInference({ tile_id: result.tile_id, mask_indices: buildPresetMask('center') })
                }
              >
                CENTER HOLE (36)
              </button>
              <button
                type="button"
                className="btn-tactile compact"
                onClick={() =>
                  result && runInference({ tile_id: result.tile_id, mask_indices: buildPresetMask('clear') })
                }
              >
                UNMASKED (0)
              </button>
            </div>

            <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', alignItems: 'center' }}>
              <button
                type="button"
                className={`btn-tactile compact ${showLattice ? 'selected' : ''}`}
                onClick={() => setShowLattice((v) => !v)}
                title="Toggle 8x8 patch grid"
              >
                <Grid size={11} /> 8×8 GRID
              </button>
              <button
                type="button"
                className={`btn-tactile compact ${showHeatmap ? 'selected' : ''}`}
                onClick={() => setShowHeatmap((v) => !v)}
                title="Overlay per-patch squared error thermal map"
              >
                <Flame size={11} /> MSE MAP
              </button>
              <button
                type="button"
                className={`btn-tactile compact ${showRawDecoder ? 'selected' : ''}`}
                onClick={() => setShowRawDecoder((v) => !v)}
                title="Switch between pasted reconstruction and raw decoder output"
              >
                <Layers size={11} /> {showRawDecoder ? 'RAW DECODER' : 'COMPOSITE'}
              </button>
              <button
                type="button"
                className={`btn-tactile compact ${pixelated ? 'selected' : ''}`}
                onClick={() => setPixelated((v) => !v)}
              >
                <Eye size={11} /> {pixelated ? '64px CRISP' : 'SMOOTH'}
              </button>
              <button
                type="button"
                className={`btn-tactile compact ${splitCompare ? 'selected' : ''}`}
                onClick={() => setSplitCompare((v) => !v)}
              >
                <SlidersHorizontal size={11} /> WIPE COMPARE
              </button>
            </div>
          </div>

          {/* Triptych OR Split-Curtain Optical Wipe */}
          {!splitCompare ? (
            <div className="mae-triptych">
              {/* PLATE I: Masked Input (Interactive Paintable 8x8 Grid) */}
              <div className="plate-frame">
                <div className="plate-caption">
                  <span>I · MASKED INPUT (PAINTABLE)</span>
                  <span>{result ? `${result.mask_stats.visible_count} VIS` : ''}</span>
                </div>
                <div className={`satellite-stage ${pixelated ? 'pixelated' : ''}`}>
                  {result && <img src={result.images.masked} alt="Masked satellite input" />}
                  <div className="patch-lattice-8x8" onPointerLeave={() => setHoverPatch(null)}>
                    {Array.from({ length: 64 }, (_, idx) => (
                      <div
                        key={idx}
                        className="patch-cell"
                        style={{
                          borderColor: showLattice ? 'rgba(255,255,255,0.22)' : 'transparent',
                          outline: hoverPatch === idx ? '2px solid #ffffff' : 'none',
                        }}
                        onPointerDown={() => handlePatchPointerDown(idx)}
                        onPointerEnter={() => handlePatchPointerEnter(idx)}
                      />
                    ))}
                  </div>
                </div>
              </div>

              {/* PLATE II: MAE Reconstruction + Optional MSE Thermal Overlay */}
              <div className="plate-frame">
                <div className="plate-caption">
                  <span>{showRawDecoder ? 'II · RAW DECODER PRED' : 'II · RECONSTRUCTION'}</span>
                  <span>MSE {result ? result.mask_stats.masked_mse.toFixed(4) : '—'}</span>
                </div>
                <div className={`satellite-stage ${pixelated ? 'pixelated' : ''}`}>
                  {result && (
                    <img
                      src={showRawDecoder ? result.images.raw_decoder : result.images.reconstruction}
                      alt="MAE reconstruction"
                    />
                  )}
                  {(showLattice || showHeatmap || hoverPatch !== null) && (
                    <div className="patch-lattice-8x8" onPointerLeave={() => setHoverPatch(null)}>
                      {Array.from({ length: 64 }, (_, idx) => {
                        const p = result?.patches?.[idx];
                        const heatAlpha =
                          showHeatmap && p
                            ? Math.min(0.72, (p.mse / maxMse) * 0.72)
                            : 0;
                        return (
                          <div
                            key={idx}
                            className="patch-cell"
                            style={{
                              borderColor: showLattice ? 'rgba(255,255,255,0.18)' : 'transparent',
                              backgroundColor: showHeatmap
                                ? `rgba(239, 68, 35, ${heatAlpha.toFixed(3)})`
                                : 'transparent',
                              outline: hoverPatch === idx ? '2px solid var(--accent)' : 'none',
                            }}
                            onPointerEnter={() => setHoverPatch(idx)}
                          />
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>

              {/* PLATE III: Original Ground Truth */}
              <div className="plate-frame">
                <div className="plate-caption">
                  <span>III · SENTINEL-2 ORIGINAL</span>
                  <span>64×64 RGB</span>
                </div>
                <div className={`satellite-stage ${pixelated ? 'pixelated' : ''}`}>
                  {result && <img src={result.images.original} alt="Original Sentinel-2 tile" />}
                  {(showLattice || hoverPatch !== null) && (
                    <div className="patch-lattice-8x8" onPointerLeave={() => setHoverPatch(null)}>
                      {Array.from({ length: 64 }, (_, idx) => (
                        <div
                          key={idx}
                          className="patch-cell"
                          style={{
                            borderColor: showLattice ? 'rgba(255,255,255,0.16)' : 'transparent',
                            outline: hoverPatch === idx ? '2px solid #34d399' : 'none',
                          }}
                          onPointerEnter={() => setHoverPatch(idx)}
                        />
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          ) : (
            /* Split-Curtain Optical Wipe Comparator */
            <div style={{ maxWidth: 430, margin: '0 auto' }}>
              <div className="plate-caption" style={{ marginBottom: 6 }}>
                <span>LEFT: MAE RECONSTRUCTION</span>
                <span>WIPE {curtainPct}%</span>
                <span>RIGHT: SENTINEL-2 ORIGINAL</span>
              </div>
              <div className={`satellite-stage ${pixelated ? 'pixelated' : ''}`}>
                {result && (
                  <>
                    <img src={result.images.original} alt="Original tile" />
                    <div
                      style={{
                        position: 'absolute',
                        inset: 0,
                        clipPath: `inset(0 ${100 - curtainPct}% 0 0)`,
                      }}
                    >
                      <img src={result.images.reconstruction} alt="Reconstructed tile" />
                    </div>
                    <div
                      style={{
                        position: 'absolute',
                        top: 0,
                        bottom: 0,
                        left: `${curtainPct}%`,
                        width: 2,
                        background: 'var(--accent)',
                        boxShadow: '0 0 0 1px #ffffff',
                      }}
                    />
                  </>
                )}
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={curtainPct}
                onChange={(e) => setCurtainPct(Number(e.target.value))}
                className="vernier-slider"
                style={{ marginTop: 10 }}
              />
            </div>
          )}

          {/* Synchronized Patch Loupe Telemetry Footer */}
          {activePatchInfo && (
            <div
              className="font-mono-tech"
              style={{
                marginTop: 14,
                padding: '9px 12px',
                border: '1px solid var(--rule-hairline)',
                background: 'var(--bg-panel)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
                fontSize: 11,
                flexWrap: 'wrap',
              }}
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                <Crosshair size={13} color="var(--accent)" />
                <strong>
                  PATCH #{String(activePatchInfo.index).padStart(2, '0')} [{activePatchInfo.row},{activePatchInfo.col}]
                </strong>
              </span>
              <span style={{ color: activePatchInfo.masked ? 'var(--accent)' : 'var(--status-ok)', fontWeight: 700 }}>
                {activePatchInfo.masked ? 'MASKED' : 'VISIBLE'}
              </span>
              <span>MSE: {activePatchInfo.mse.toFixed(5)}</span>
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                RGB({activePatchInfo.rgb.join(', ')})
                <span
                  style={{
                    display: 'inline-block',
                    width: 12,
                    height: 12,
                    border: '1px solid var(--rule-strong)',
                    backgroundColor: `rgb(${activePatchInfo.rgb.map((v) => Math.round(v * 255)).join(',')})`,
                  }}
                />
              </span>
            </div>
          )}
        </section>

        {/* RIGHT COLUMN: 10-Class Land-Cover Linear Probe */}
        <aside className="lab-panel">
          <div className="panel-header">
            <h3 className="panel-title">Land-Cover Prediction</h3>
            <Compass size={16} color="var(--accent)" />
          </div>

          {result && (
            <>
              <div
                style={{
                  padding: '11px 12px',
                  border: '1px solid var(--rule-strong)',
                  background: 'var(--bg-elevated)',
                  marginBottom: 14,
                }}
              >
                <div
                  className="font-serif-editorial"
                  style={{ fontSize: 27, lineHeight: 1.08, color: 'var(--ink-primary)' }}
                >
                  {result.prediction.label}
                </div>
                <div
                  className="font-mono-tech"
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    marginTop: 7,
                    fontSize: 11,
                  }}
                >
                  <span>{(result.prediction.confidence * 100).toFixed(1)}%</span>
                  <span
                    style={{
                      color: result.prediction.correct ? 'var(--status-ok)' : 'var(--status-warn)',
                      fontWeight: 700,
                    }}
                  >
                    {result.prediction.correct
                      ? `✓ GT: ${result.ground_truth.label}`
                      : `GT: ${result.ground_truth.label}`}
                  </span>
                </div>
              </div>

              <div className="prob-list">
                {result.probabilities.map((p, idx) => {
                  const isTop = idx === 0;
                  const isGt = p.id === result.ground_truth.id;
                  return (
                    <div
                      key={p.id}
                      className={`prob-row ${isTop ? 'top-pred' : ''} ${isGt ? 'true-class' : ''}`}
                    >
                      <div className="prob-row-top">
                        <span>
                          <strong>{p.code}</strong> {p.label} {isGt ? '★' : ''}
                        </span>
                        <span>{(p.prob * 100).toFixed(1)}%</span>
                      </div>
                      <div className="prob-track">
                        <div className="prob-fill" style={{ width: `${Math.max(1.5, p.prob * 100)}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
