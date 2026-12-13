# The Generative Quartet — Interactive Web Instrument (`app/`)

Unified four-paradigm web application fulfilling **Section 2.7 (`F.1`)** and **Section 1.3** of the assignment.

## Quick Start (Single-Command Full-Stack Server)

From the repository root (`generative-quartet/`):

```powershell
.\.venv\Scripts\python.exe -m app.server
```

Open **http://127.0.0.1:8000** in your browser. FastAPI serves both the `/api/*` PyTorch inference routes and the compiled production frontend (`app/dist/`).

## Frontend Hot-Reload Development

If editing React/CSS files inside `app/src/`:

```powershell
# Terminal 1 (from repo root)
.\.venv\Scripts\python.exe -m app.server

# Terminal 2
cd app
npm install
npm run dev
```

Vite runs on **http://127.0.0.1:5173** and proxies `/api` requests to `http://127.0.0.1:8000`. Rebuild production assets anytime with `npm run build`.

## Connecting Trained Checkpoints

Drop trained weights into any of these paths and click **SYNC WEIGHTS** in the masthead (or restart `app.server`):

- **Part A (MAE + Linear Probe)**: `checkpoints/mae/mae_best.pt` (or `mae.pt`)
- **Part B (Conv-VAE)**: `checkpoints/vae/vae_best.pt` (or `vae.pt`)
- **Part C (Class-UNet2D DDPM)**: `checkpoints/diffusion/ddpm_best.pt` (or `unet.pt`)
- **Part D (BioASQ PubMed RAG)**: `checkpoints/rag/chunks.jsonl` and `checkpoints/rag/chunk_emb.npy` (active automatically)
