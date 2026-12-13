import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  Cpu,
  ExternalLink,
  FileText,
  Search,
  Sparkles,
} from 'lucide-react';
import { api } from '../utils/api';

function renderAnswerWithInteractiveCitations(answerText, activeRank, onHoverRank, onClickRank) {
  if (!answerText) return null;
  const parts = answerText.split(/(\[\d+\])/g);
  return parts.map((part, i) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (match) {
      const rank = Number(match[1]);
      return (
        <button
          key={`cite-${i}-${rank}`}
          type="button"
          className={`inline-cite-badge ${activeRank === rank ? 'active' : ''}`}
          onMouseEnter={() => onHoverRank(rank)}
          onMouseLeave={() => onHoverRank(null)}
          onClick={() => onClickRank(rank)}
          title={`Jump to Passage [${rank}]`}
        >
          [{rank}]
        </button>
      );
    }
    return <React.Fragment key={`txt-${i}`}>{part}</React.Fragment>;
  });
}

function highlightPassageTerms(text, query) {
  if (!query || !text) return text;
  const terms = Array.from(
    new Set(
      query
        .toLowerCase()
        .replace(/[^a-z0-9\s-]/g, ' ')
        .split(/\s+/)
        .filter((w) => w.length >= 4 && !['what', 'which', 'does', 'with', 'from', 'that', 'this', 'have'].includes(w))
    )
  );
  if (!terms.length) return text;
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const regex = new RegExp(`(${escaped.join('|')})`, 'gi');
  const chunks = text.split(regex);
  return chunks.map((seg, idx) =>
    idx % 2 === 1 ? (
      <mark
        key={idx}
        style={{
          background: 'var(--accent-soft)',
          color: 'var(--ink-primary)',
          padding: '0 2px',
          borderBottom: '1px solid var(--accent)',
        }}
      >
        {seg}
      </mark>
    ) : (
      seg
    )
  );
}

export default function RagBiomedicalCodex({ bootstrap }) {
  const presets = bootstrap?.rag_presets || [];
  const [question, setQuestion] = useState(
    presets[0]?.question || 'Is tirabrutinib effective for lymphoma?'
  );
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [useQwen, setUseQwen] = useState(false);
  const [loadingQwen, setLoadingQwen] = useState(false);
  const [highlightedRank, setHighlightedRank] = useState(null);
  const [filterCitedOnly, setFilterCitedOnly] = useState(false);

  const submitQuestion = async (qText = question, qwenFlag = useQwen) => {
    if (!qText.trim()) return;
    setLoading(true);
    try {
      const data = await api.ragAsk({
        question: qText.trim(),
        top_k: 5,
        use_qwen: qwenFlag,
      });
      setResult(data);
      setHighlightedRank(null);
    } catch (err) {
      console.error('RAG query error:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    submitQuestion(presets[0]?.question || question, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleEnableQwen = async () => {
    if (useQwen) {
      setUseQwen(false);
      return;
    }
    setLoadingQwen(true);
    try {
      const res = await api.ragLoadQwen();
      if (res.loaded) {
        setUseQwen(true);
        submitQuestion(question, true);
      }
    } catch (err) {
      console.error('Qwen load error:', err);
    } finally {
      setLoadingQwen(false);
    }
  };

  const visiblePassages = useMemo(() => {
    if (!result?.passages) return [];
    if (!filterCitedOnly) return result.passages;
    const cited = result.passages.filter((p) => p.cited);
    return cited.length ? cited : result.passages;
  }, [result, filterCitedOnly]);

  const scrollToPassage = (rank) => {
    setFilterCitedOnly(false);
    setHighlightedRank(rank);
    const el = document.getElementById(`pubmed-passage-${rank}`);
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  };

  return (
    <div>
      {/* Query Console Panel */}
      <section className="lab-panel elevated">
        <div className="panel-header" style={{ marginBottom: 10 }}>
          <h3 className="panel-title">Biomedical Question</h3>
          <button
            type="button"
            className={`btn-tactile compact ${useQwen ? 'selected' : ''}`}
            disabled={loadingQwen}
            onClick={handleEnableQwen}
            title="Toggle full Qwen/Qwen2.5-1.5B-Instruct causal LM decoding"
          >
            <Cpu size={12} />
            {loadingQwen
              ? 'LOADING QWEN2.5-1.5B...'
              : useQwen
              ? 'QWEN2.5-1.5B ACTIVE'
              : 'LOAD QWEN2.5-1.5B LLM'}
          </button>
        </div>

        <form
          className="rag-query-box"
          onSubmit={(e) => {
            e.preventDefault();
            submitQuestion(question, useQwen);
          }}
        >
          <input
            type="text"
            className="rag-input"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Enter a biomedical research question (e.g., Is capmatinib effective for glioblastoma?)..."
            aria-label="Biomedical research question"
          />
          <button type="submit" className="btn-tactile primary" disabled={loading}>
            <Search size={15} /> {loading ? 'RETRIEVING...' : 'RETRIEVE & ANSWER'}
          </button>
        </form>

        {/* Preset BioASQ Benchmark Chips */}
        <div className="preset-chips">
          {presets.map((p) => (
            <button
              key={p.qid}
              type="button"
              className="preset-chip"
              onClick={() => {
                setQuestion(p.question);
                submitQuestion(p.question, useQwen);
              }}
            >
              <strong style={{ color: 'var(--accent)' }}>{p.tag}:</strong> {p.question}
            </button>
          ))}
        </div>
      </section>

      {/* Main Split Answer & Evidence Dossier */}
      <div className="rag-layout" style={{ marginTop: 18 }}>
        {/* LEFT COLUMN: Grounded Answer + Mandatory Medical Notice + Abstract Ranking */}
        <section className="lab-panel elevated">
          <div className="panel-header">
            <h3 className="panel-title">Answer</h3>
          </div>

          {result ? (
            <>
              <div className="answer-prose">
                {renderAnswerWithInteractiveCitations(
                  result.answer,
                  highlightedRank,
                  setHighlightedRank,
                  scrollToPassage
                )}
              </div>

              {/* Cited Abstract Summary Pills */}
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 12 }}>
                {result.citations.length > 0 ? (
                  result.citations.map((cRank) => {
                    const pObj = result.passages[cRank - 1];
                    if (!pObj) return null;
                    return (
                      <button
                        key={cRank}
                        type="button"
                        className={`btn-tactile compact ${highlightedRank === cRank ? 'selected' : ''}`}
                        onMouseEnter={() => setHighlightedRank(cRank)}
                        onMouseLeave={() => setHighlightedRank(null)}
                        onClick={() => scrollToPassage(cRank)}
                      >
                        <Sparkles size={11} /> [{cRank}] ABSTRACT ID: {pObj.abstract_id} (cos={pObj.score.toFixed(3)})
                      </button>
                    );
                  })
                ) : (
                  <span className="font-mono-tech" style={{ fontSize: 11, color: 'var(--status-warn)' }}>
                    GUARDRAIL TRIGGERED: Model abstained (“I don’t know”) due to insufficient passage support.
                  </span>
                )}
              </div>

              {/* MANDATORY MEDICAL CONTENT NOTICE (Assignment Section 1.3 & F.1 exact string) */}
              <div className="medical-notice-banner" role="note" aria-label="Educational medical disclaimer">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 9 }}>
                  <AlertTriangle size={16} color="var(--status-warn)" />
                  <span>For educational use only. Not medical advice.</span>
                </span>
              </div>

              {/* Section D.3 Abstract-Level Aggregation Table */}
              <div style={{ marginTop: 18, paddingTop: 14, borderTop: '1px solid var(--rule-hairline)' }}>
                <div className="font-mono-tech" style={{ fontSize: 10.5, color: 'var(--ink-muted)', marginBottom: 8 }}>
                  TOP-10 ABSTRACTS
                </div>
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
                    gap: 6,
                  }}
                >
                  {(result.top_abstracts || []).map((ab) => {
                    const isCited = result.cited_abstract_ids.includes(ab.abstract_id);
                    return (
                      <a
                        key={ab.abstract_id}
                        href={`https://pubmed.ncbi.nlm.nih.gov/${ab.abstract_id}/`}
                        target="_blank"
                        rel="noreferrer"
                        className="font-mono-tech"
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          padding: '5px 8px',
                          fontSize: 11,
                          textDecoration: 'none',
                          color: 'var(--ink-primary)',
                          background: isCited ? 'var(--accent-soft)' : 'var(--bg-panel)',
                          border: `1px solid ${isCited ? 'var(--accent)' : 'var(--rule-subtle)'}`,
                        }}
                      >
                        <span>
                          #{ab.rank} PMID:{ab.abstract_id} {isCited ? '★' : ''}
                        </span>
                        <span style={{ color: 'var(--ink-secondary)' }}>{ab.score.toFixed(4)}</span>
                      </a>
                    );
                  })}
                </div>
              </div>
            </>
          ) : (
            <div className="font-mono-tech" style={{ padding: 24, color: 'var(--ink-muted)' }}>
              Searching 79,332 PubMed abstract chunks...
            </div>
          )}
        </section>

        {/* RIGHT COLUMN: Retrieved Top-5 Passages [1]-[5] with Abstract IDs */}
        <aside className="lab-panel">
          <div className="panel-header">
            <h3 className="panel-title">Cited Passages</h3>
            <div style={{ display: 'flex', gap: 6 }}>
              <button
                type="button"
                className={`btn-tactile compact ${!filterCitedOnly ? 'selected' : ''}`}
                onClick={() => setFilterCitedOnly(false)}
              >
                ALL TOP-5
              </button>
              <button
                type="button"
                className={`btn-tactile compact ${filterCitedOnly ? 'selected' : ''}`}
                onClick={() => setFilterCitedOnly(true)}
              >
                CITED ONLY ({result?.citations?.length || 0})
              </button>
            </div>
          </div>

          <div className="passage-stack">
            {visiblePassages.map((p) => {
              const isHi = highlightedRank === p.rank;
              return (
                <article
                  key={p.chunk_id}
                  id={`pubmed-passage-${p.rank}`}
                  className={`passage-card ${p.cited ? 'is-cited' : ''} ${isHi ? 'is-highlighted' : ''}`}
                  onMouseEnter={() => setHighlightedRank(p.rank)}
                  onMouseLeave={() => setHighlightedRank(null)}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: 8,
                      flexWrap: 'wrap',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                      <span
                        className="font-mono-tech"
                        style={{
                          padding: '2px 7px',
                          background: p.cited ? 'var(--accent)' : 'var(--bg-well)',
                          color: p.cited ? '#ffffff' : 'var(--ink-primary)',
                          fontWeight: 700,
                          fontSize: 11.5,
                        }}
                      >
                        [{p.rank}]
                      </span>

                      <span className="font-mono-tech" style={{ fontSize: 11.5, fontWeight: 700 }}>
                        <FileText size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                        Abstract ID: {p.abstract_id}
                      </span>

                      {p.cited && (
                        <span
                          className="font-mono-tech"
                          style={{
                            fontSize: 9.5,
                            padding: '1px 6px',
                            border: '1px solid var(--accent)',
                            color: 'var(--accent)',
                            fontWeight: 700,
                          }}
                        >
                          CITED IN ANSWER
                        </span>
                      )}
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span className="font-mono-tech" style={{ fontSize: 11, color: 'var(--ink-secondary)' }}>
                        cos θ = <strong>{p.score.toFixed(4)}</strong> · {p.word_count}w
                      </span>
                      <a
                        href={p.pubmed_url}
                        target="_blank"
                        rel="noreferrer"
                        className="font-mono-tech"
                        style={{
                          fontSize: 10.5,
                          color: 'var(--accent)',
                          textDecoration: 'none',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: 3,
                        }}
                        title="Open abstract on NCBI PubMed"
                      >
                        PUBMED <ExternalLink size={11} />
                      </a>
                    </div>
                  </div>

                  {/* Cosine bar gauge */}
                  <div className="prob-track" style={{ height: 4, marginTop: 7 }}>
                    <div
                      className="prob-fill"
                      style={{
                        width: `${Math.min(100, Math.max(8, p.score * 100))}%`,
                        background: p.cited ? 'var(--accent)' : 'var(--ink-muted)',
                      }}
                    />
                  </div>

                  <p className="passage-text">{highlightPassageTerms(p.text, result?.question)}</p>
                </article>
              );
            })}
          </div>
        </aside>
      </div>
    </div>
  );
}
