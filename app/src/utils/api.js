const BASE = '';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore non-json body
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  bootstrap: () => request('/api/bootstrap'),
  refreshCheckpoints: () => request('/api/checkpoints/refresh', { method: 'POST' }),
  maeReconstruct: (payload) =>
    request('/api/mae/reconstruct', { method: 'POST', body: JSON.stringify(payload) }),
  vaeSample: (payload) =>
    request('/api/vae/sample', { method: 'POST', body: JSON.stringify(payload) }),
  vaeInterpolate: (payload) =>
    request('/api/vae/interpolate', { method: 'POST', body: JSON.stringify(payload) }),
  vaeDecode: (z) =>
    request('/api/vae/decode', { method: 'POST', body: JSON.stringify({ z }) }),
  ddpmGenerate: (payload) =>
    request('/api/ddpm/generate', { method: 'POST', body: JSON.stringify(payload) }),
  ragAsk: (payload) =>
    request('/api/rag/ask', { method: 'POST', body: JSON.stringify(payload) }),
  ragLoadQwen: () =>
    request('/api/rag/load-qwen', { method: 'POST' }),
};
