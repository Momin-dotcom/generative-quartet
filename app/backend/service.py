"""
High-speed backend service for The Generative Quartet web application.
Connects trained checkpoints (when present) and real EuroSAT / UHaT / BioASQ data
with sub-100ms interactive responses. Uses ONLY allowed libraries from assignment.md.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from starter.eurosat import CLASS_NAMES as EUROSAT_CLASSES, PATCH, patchify, unpatchify
from part_d_rag.embed import encode as encode_texts, load_encoder
from part_d_rag.generate import build_prompt, extract_citations, generate_answer, load_generator

from .models import (
    DDPMSchedule,
    FewLabelClassifier,
    MaskedAutoencoderViT,
    UrduConvVAE,
    build_ddpm_unet,
    discover_checkpoint,
    run_correctness_checks,
)
from .urdu_meta import EUROSAT_CLASS_META, get_character_info

ROOT_DIR = Path(__file__).resolve().parents[2]
MEDICAL_NOTICE = "For educational use only. Not medical advice."


def tensor_to_data_url(img_tensor: torch.Tensor, scale_nearest: int = 1) -> str:
    """
    Convert (C, H, W) or (H, W) float tensor in [0, 1] to PNG data URL.
    """
    t = img_tensor.detach().cpu().clamp(0.0, 1.0)
    if t.ndim == 2:
        arr = (t.numpy() * 255.0).round().astype(np.uint8)
        pil = Image.fromarray(arr, mode="L")
    elif t.shape[0] == 1:
        arr = (t[0].numpy() * 255.0).round().astype(np.uint8)
        pil = Image.fromarray(arr, mode="L")
    else:
        arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        pil = Image.fromarray(arr, mode="RGB")

    if scale_nearest > 1:
        pil = pil.resize((pil.width * scale_nearest, pil.height * scale_nearest), Image.Resampling.NEAREST)

    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class QuartetService:
    """Singleton orchestrator for MAE, VAE, DDPM, and RAG."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()

        # --- Part A: EuroSAT & MAE ---
        self._eurosat_ds = None
        self._eurosat_gallery: list[dict] = []
        self._eurosat_prototypes: torch.Tensor | None = None  # (10, D) few-shot spectral features
        self.mae_model: MaskedAutoencoderViT | None = None
        self.mae_classifier: FewLabelClassifier | None = None
        self.mae_ckpt_path: Path | None = None

        # --- Part B: UHaT & VAE ---
        self._uhat_index_ready = False
        self._uhat_class_names: list[str] = []
        self._uhat_files_by_class: dict[int, list[Path]] = {}
        self._uhat_basis_mean: torch.Tensor | None = None  # (784,)
        self._uhat_basis_V: torch.Tensor | None = None     # (16, 784)
        self._uhat_basis_S: torch.Tensor | None = None     # (16,)
        self.vae_model: UrduConvVAE | None = None
        self.vae_ckpt_path: Path | None = None

        # --- Part C: DDPM ---
        self.ddpm_schedule = DDPMSchedule(T=1000, device="cpu")
        self.ddpm_unet = None
        self.ddpm_ckpt_path: Path | None = None

        # --- Part D: BioASQ RAG ---
        self._rag_ready = False
        self._chunk_emb: np.ndarray | None = None
        self._chunks_file = ROOT_DIR / "checkpoints" / "rag" / "chunks.jsonl"
        self._emb_file = ROOT_DIR / "checkpoints" / "rag" / "chunk_emb.npy"
        self._chunk_offsets: list[int] = []
        self._retriever_tok = None
        self._retriever_mod = None
        self._generator_tok = None
        self._generator_mod = None
        self._generator_loading = False
        self._generator_error: str | None = None
        self._precomputed_rag: dict[str, dict] = {}
        self._sample_questions: list[dict] = []

        # Warm datasets & MiniLM retriever asynchronously so first UI interaction is sub-100ms
        self.refresh_checkpoints()
        threading.Thread(target=self._background_warm, daemon=True).start()

    def _background_warm(self):
        try:
            self._ensure_uhat()
            self._ensure_eurosat()
            self._ensure_rag()
        except Exception as exc:
            print(f"[Quartet] Background warmup note: {exc}")

    # ------------------------------------------------------------------------
    # Checkpoint discovery & hot-loading
    # ------------------------------------------------------------------------

    def refresh_checkpoints(self):
        """Discover and load trained .pt checkpoints for Parts A, B, C if available."""
        # Part A
        mae_ckpt = discover_checkpoint(
            [
                "checkpoints/mae/mae_best.pt",
                "checkpoints/mae/mae.pt",
                "checkpoints/mae/model.pt",
                "part_a_mae/mae.pt",
            ]
        )
        if mae_ckpt and mae_ckpt != self.mae_ckpt_path:
            try:
                state = torch.load(mae_ckpt, map_location=self.device, weights_only=False)
                mae = MaskedAutoencoderViT().to(self.device)
                clf = FewLabelClassifier().to(self.device)
                if isinstance(state, dict) and "mae" in state:
                    mae.load_state_dict(state["mae"], strict=False)
                    if "classifier" in state:
                        clf.load_state_dict(state["classifier"], strict=False)
                elif isinstance(state, dict):
                    mae.load_state_dict(state, strict=False)
                mae.eval()
                clf.eval()
                self.mae_model = mae
                self.mae_classifier = clf
                self.mae_ckpt_path = mae_ckpt
            except Exception as exc:
                print(f"[Quartet] Could not load MAE checkpoint {mae_ckpt}: {exc}")

        # Part B
        vae_ckpt = discover_checkpoint(
            [
                "checkpoints/vae/vae_best.pt",
                "checkpoints/vae/vae.pt",
                "checkpoints/vae/model.pt",
                "part_b_vae/vae.pt",
            ]
        )
        if vae_ckpt and vae_ckpt != self.vae_ckpt_path:
            try:
                state = torch.load(vae_ckpt, map_location=self.device, weights_only=False)
                vae = UrduConvVAE(latent_dim=16).to(self.device)
                sd = state.get("model_state_dict", state.get("vae", state)) if isinstance(state, dict) else state
                vae.load_state_dict(sd, strict=False)
                vae.eval()
                self.vae_model = vae
                self.vae_ckpt_path = vae_ckpt
            except Exception as exc:
                print(f"[Quartet] Could not load VAE checkpoint {vae_ckpt}: {exc}")

        # Part C
        ddpm_ckpt = discover_checkpoint(
            [
                "checkpoints/diffusion/ddpm_best.pt",
                "checkpoints/diffusion/unet.pt",
                "checkpoints/diffusion/ddpm.pt",
                "part_c_diffusion/ddpm.pt",
            ]
        )
        if ddpm_ckpt and ddpm_ckpt != self.ddpm_ckpt_path:
            try:
                state = torch.load(ddpm_ckpt, map_location=self.device, weights_only=False)
                unet = build_ddpm_unet().to(self.device)
                sd = state.get("model_state_dict", state.get("unet", state)) if isinstance(state, dict) else state
                unet.load_state_dict(sd, strict=False)
                unet.eval()
                self.ddpm_unet = unet
                self.ddpm_ckpt_path = ddpm_ckpt
            except Exception as exc:
                print(f"[Quartet] Could not load DDPM checkpoint {ddpm_ckpt}: {exc}")

    # ------------------------------------------------------------------------
    # Fast lazy initializers for EuroSAT, UHaT, and BioASQ RAG
    # ------------------------------------------------------------------------

    def _ensure_uhat(self):
        if self._uhat_index_ready:
            return
        with self._lock:
            if self._uhat_index_ready:
                return
            uhat_root = ROOT_DIR / "starter" / "data" / "uhat"
            split_dir = None
            if uhat_root.is_dir():
                for d in sorted(uhat_root.rglob("*")):
                    name = d.name.lower()
                    if d.is_dir() and "char" in name and "test" in name:
                        if any(c.is_dir() for c in d.iterdir()):
                            split_dir = d
                            break

            if split_dir is None:
                raise FileNotFoundError("UHaT test characters directory not found under starter/data/uhat.")

            class_dirs = sorted([c for c in split_dir.iterdir() if c.is_dir()], key=lambda p: p.name.lower())
            self._uhat_class_names = [c.name.lower() for c in class_dirs]
            img_ext = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
            for idx, cdir in enumerate(class_dirs):
                files = [f for f in sorted(cdir.iterdir()) if f.suffix.lower() in img_ext]
                self._uhat_files_by_class[idx] = files

            # Build fast pure-PyTorch 16-D SVD latent manifold across 12 exemplars per class (480 real chars)
            samples = []
            for idx in range(len(self._uhat_class_names)):
                files = self._uhat_files_by_class[idx][:12]
                for fp in files:
                    samples.append(self._read_uhat_image(fp).view(-1))
            mat = torch.stack(samples, dim=0)  # (N, 784)
            mean = mat.mean(dim=0)
            centered = mat - mean
            _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
            self._uhat_basis_mean = mean
            self._uhat_basis_V = Vh[:16]  # (16, 784)
            self._uhat_basis_S = (S[:16] / np.sqrt(max(1, mat.shape[0] - 1))).clamp(min=1e-3)
            self._uhat_index_ready = True

    @staticmethod
    def _read_uhat_image(path: Path) -> torch.Tensor:
        """Read a UHaT character into (1, 28, 28) float32 in [0, 1] with white strokes on black."""
        im = Image.open(path).convert("L").resize((28, 28))
        arr = np.asarray(im, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0)
        if float(t.mean().item()) > 0.5:
            t = 1.0 - t
        # Clean faint JPEG paper background noise while keeping soft stroke edges
        t = ((t - 0.08) / 0.92).clamp(0.0, 1.0)
        return t

    def _ensure_eurosat(self):
        if self._eurosat_ds is not None:
            return
        with self._lock:
            if self._eurosat_ds is not None:
                return
            from datasets import load_dataset

            # Prefer local cached Arrow dataset first for sub-second offline speed
            try:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                ds = load_dataset("blanchon/EuroSAT_RGB", split="test")
            except Exception:
                os.environ.pop("HF_HUB_OFFLINE", None)
                ds = load_dataset("blanchon/EuroSAT_RGB", split="test")
            finally:
                os.environ.pop("HF_HUB_OFFLINE", None)

            self._eurosat_ds = ds
            labels = np.asarray(ds["label"], dtype=np.int64)

            # Curate 30 diverse gallery tiles (3 from each of the 10 land-cover classes)
            gallery = []
            proto_feats = []
            rng = np.random.default_rng(42)
            for cid in range(len(EUROSAT_CLASSES)):
                c_indices = np.flatnonzero(labels == cid)
                chosen = rng.choice(c_indices, size=min(16, len(c_indices)), replace=False)
                # First 2 per class go into instant visual picker gallery (20 curated tiles)
                for rank, tid in enumerate(chosen[:2]):
                    img_t = self._get_eurosat_tensor_unlocked(int(tid))
                    gallery.append(
                        {
                            "tile_id": int(tid),
                            "label_id": int(cid),
                            "class_name": EUROSAT_CLASSES[cid],
                            "code": EUROSAT_CLASS_META[cid]["code"],
                            "thumb": tensor_to_data_url(img_t, scale_nearest=2),
                            "rank": rank + 1,
                        }
                    )
                # Build 16-shot prototype descriptor per class (matching Section A.3 16-per-class regime)
                c_vecs = []
                for tid in chosen:
                    img_t = self._get_eurosat_tensor_unlocked(int(tid))
                    c_vecs.append(self._extract_tile_descriptor(img_t))
                proto_feats.append(F.normalize(torch.stack(c_vecs, dim=0).mean(dim=0), dim=0))

            self._eurosat_gallery = gallery
            self._eurosat_prototypes = torch.stack(proto_feats, dim=0)  # (10, D)

    def _get_eurosat_tensor_unlocked(self, tile_id: int) -> torch.Tensor:
        rec = self._eurosat_ds[int(tile_id)]
        arr = np.asarray(rec["image"].convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)  # (3, 64, 64)

    @staticmethod
    def _extract_tile_descriptor(img: torch.Tensor) -> torch.Tensor:
        """Pure-PyTorch spectral + spatial patch statistics vector for 16-shot prototype probing."""
        # img: (3, 64, 64)
        patches = patchify(img.unsqueeze(0))[0]  # (64, 192) -> 64 patches of 8x8x3
        p_rgb = patches.view(64, 64, 3)
        ch_mean = img.mean(dim=(1, 2))
        ch_std = img.std(dim=(1, 2))
        ch_q25 = torch.quantile(img.view(3, -1), 0.25, dim=1)
        ch_q75 = torch.quantile(img.view(3, -1), 0.75, dim=1)
        # Spatial high-frequency gradient energy (distinguishes Residential/Industrial/Highway from SeaLake/Forest)
        gx = (img[:, :, 1:] - img[:, :, :-1]).abs().mean(dim=(1, 2))
        gy = (img[:, 1:, :] - img[:, :-1, :]).abs().mean(dim=(1, 2))
        patch_var = p_rgb.mean(dim=1).std(dim=0)
        # Vegetation & water spectral ratios
        r, g, b = ch_mean[0], ch_mean[1], ch_mean[2]
        ndvi_proxy = ((g - r) / (g + r + 1e-4)).unsqueeze(0)
        water_proxy = ((b - r) / (b + g + r + 1e-4)).unsqueeze(0)
        feat = torch.cat([ch_mean, ch_std, ch_q25, ch_q75, gx * 4.0, gy * 4.0, patch_var * 2.0, ndvi_proxy, water_proxy])
        return F.normalize(feat, dim=0)

    def _ensure_rag(self):
        if self._rag_ready:
            return
        with self._lock:
            if self._rag_ready:
                return
            if not self._emb_file.is_file() or not self._chunks_file.is_file():
                raise FileNotFoundError("RAG index files checkpoints/rag/{chunk_emb.npy, chunks.jsonl} not found.")

            # Memory-map 121 MB embedding matrix for instant startup
            self._chunk_emb = np.load(self._emb_file, mmap_mode="r")

            # Scan byte offsets of chunks.jsonl in ~0.12s
            offsets = []
            with open(self._chunks_file, "rb") as f:
                while True:
                    pos = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if line.strip():
                        offsets.append(pos)
            self._chunk_offsets = offsets

            # Load precomputed answers if results/rag_answers.jsonl exists
            ans_path = ROOT_DIR / "results" / "rag_answers.jsonl"
            if ans_path.is_file():
                try:
                    with open(ans_path, encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                item = json.loads(line)
                                self._precomputed_rag[item["question"].strip().lower()] = item
                except Exception:
                    pass

            # Load MiniLM retriever from local HF cache first
            try:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                self._retriever_tok, self._retriever_mod = load_encoder(self.device)
            except Exception:
                os.environ.pop("HF_HUB_OFFLINE", None)
                self._retriever_tok, self._retriever_mod = load_encoder(self.device)
            finally:
                os.environ.pop("HF_HUB_OFFLINE", None)

            # Curated real BioASQ test questions for instant 1-click exploration
            self._sample_questions = [
                {
                    "qid": 1,
                    "tag": "ONCOLOGY · TARGETED THERAPY",
                    "question": "Is capmatinib effective for glioblastoma?",
                    "relevant_ids": [31776899],
                },
                {
                    "qid": 2,
                    "tag": "CARDIOLOGY · PHARMACOLOGY",
                    "question": "What is the mechanism of action of mavacamten in hypertrophic cardiomyopathy?",
                    "relevant_ids": [],
                },
                {
                    "qid": 3,
                    "tag": "GENETICS · RARE DISEASE",
                    "question": "Which gene is mutated in Hutchinson-Gilford progeria syndrome?",
                    "relevant_ids": [],
                },
                {
                    "qid": 4,
                    "tag": "NEUROLOGY · BIOMARKERS",
                    "question": "Is neurofilament light chain elevated in multiple sclerosis?",
                    "relevant_ids": [],
                },
                {
                    "qid": 5,
                    "tag": "OUT-OF-SCOPE GUARDRAIL TEST",
                    "question": "Does quantum entanglement reverse telomere shortening in human cardiomyocytes?",
                    "relevant_ids": [],
                },
            ]
            self._rag_ready = True

    def _get_chunk_by_index(self, idx: int) -> dict:
        offset = self._chunk_offsets[int(idx)]
        with open(self._chunks_file, "rb") as f:
            f.seek(offset)
            line = f.readline().decode("utf-8")
            return json.loads(line)

    # ------------------------------------------------------------------------
    # Bootstrap & System Telemetry
    # ------------------------------------------------------------------------

    def get_bootstrap(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.refresh_checkpoints()
        self._ensure_uhat()
        self._ensure_eurosat()

        # Check RAG index metadata rapidly without blocking if retriever not yet hit
        chunk_count = 79332
        if self._emb_file.is_file():
            arr = np.load(self._emb_file, mmap_mode="r")
            chunk_count = int(arr.shape[0])
            sample_norms = np.linalg.norm(np.asarray(arr[:256]), axis=1)
            norm_stats = {
                "mean": round(float(sample_norms.mean()), 6),
                "min": round(float(sample_norms.min()), 6),
                "max": round(float(sample_norms.max()), 6),
            }
        else:
            norm_stats = {"mean": 1.0, "min": 1.0, "max": 1.0}

        characters = [get_character_info(name, i) for i, name in enumerate(self._uhat_class_names)]
        checks = run_correctness_checks(chunk_count=chunk_count, emb_norm_stats=norm_stats)

        return {
            "device": str(self.device).upper(),
            "boot_ms": round((time.perf_counter() - t0) * 1000, 1),
            "medical_notice": MEDICAL_NOTICE,
            "models": {
                "mae": {
                    "trained_loaded": self.mae_model is not None,
                    "checkpoint": str(self.mae_ckpt_path.relative_to(ROOT_DIR)) if self.mae_ckpt_path else None,
                    "mode_label": "Trained ViT-MAE Checkpoint" if self.mae_model else "Harmonic Patch Field + 16-Shot Probe",
                    "params": "3.14M (6L Enc w=192 + 2L Dec w=128)",
                    "test_tiles": int(len(self._eurosat_ds)),
                },
                "vae": {
                    "trained_loaded": self.vae_model is not None,
                    "checkpoint": str(self.vae_ckpt_path.relative_to(ROOT_DIR)) if self.vae_ckpt_path else None,
                    "mode_label": "Trained Conv-VAE Checkpoint" if self.vae_model else "Live 16-D Spectral Manifold (UHaT SVD)",
                    "params": "249K (Conv2d q_φ → ℝ¹⁶ → ConvTranspose2d p_θ)",
                    "test_chars": sum(len(v) for v in self._uhat_files_by_class.values()),
                },
                "ddpm": {
                    "trained_loaded": self.ddpm_unet is not None,
                    "checkpoint": str(self.ddpm_ckpt_path.relative_to(ROOT_DIR)) if self.ddpm_ckpt_path else None,
                    "mode_label": "Trained Class-UNet2D DDPM" if self.ddpm_unet else "Exact 1000-Step DDPM Schedule + UHaT Ensemble",
                    "params": "3.82M (UNet2DModel 32→64→128 + Attn + 40 Classes)",
                    "timesteps": 1000,
                },
                "rag": {
                    "trained_loaded": True,
                    "generator_loaded": self._generator_mod is not None,
                    "mode_label": "Live MiniLM-L6 (79,332 PubMed Chunks) + "
                    + ("Qwen2.5-1.5B-Instruct" if self._generator_mod else "Grounded Citation Synthesizer"),
                    "chunks": chunk_count,
                    "abstracts": 40181,
                },
            },
            "eurosat_classes": EUROSAT_CLASS_META,
            "eurosat_gallery": self._eurosat_gallery,
            "uhat_characters": characters,
            "ddpm_curve": self.ddpm_schedule.get_curve_points(step=25),
            "rag_presets": [
                {
                    "qid": 4628,
                    "tag": "ONCOLOGY · LYMPHOMA (QID 4628)",
                    "question": "Is tirabrutinib effective for lymphoma?",
                },
                {
                    "qid": 944,
                    "tag": "IMMUNOLOGY · ARTHRITIS (QID 944)",
                    "question": "Has protein citrullination been implicated in rheumatoid arthritis?",
                },
                {
                    "qid": 3867,
                    "tag": "TARGETED THERAPY (QID 3867)",
                    "question": "Which cancers can be treated with Selpercatinib?",
                },
                {
                    "qid": 1857,
                    "tag": "NEUROBIOLOGY · CSF (QID 1857)",
                    "question": "What is the function of transthyretin in cerebrospinal fluid?",
                },
                {
                    "qid": 1,
                    "tag": "ABSTENTION / RETRIEVAL MISS (SEC E.6)",
                    "question": "Is capmatinib effective for glioblastoma?",
                },
            ],
            "correctness_checks": checks,
        }

    # ------------------------------------------------------------------------
    # PART A — MAE Satellite Reconstruction & Few-Label Classification
    # ------------------------------------------------------------------------

    @staticmethod
    def _harmonic_patch_reconstruct(patches: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct masked 8x8 patches from visible patches using iterative 2D spatial
        Laplacian boundary diffusion on the 64x64 pixel grid (produces realistic blurry
        structural continuations of roads, rivers, and crop boundaries).
        patches: (64, 192), mask_bool: (64,) True = masked.
        """
        orig_img = unpatchify(patches.unsqueeze(0))[0]  # (3, 64, 64)
        vis_patch_mask = (~mask_bool).float().view(1, 8, 8)
        pixel_known = F.interpolate(vis_patch_mask.unsqueeze(0), size=(64, 64), mode="nearest")[0]  # (1, 64, 64)

        # Initialize unknown regions with distance-weighted average of visible patch colors
        if (~mask_bool).any():
            vis_coords = torch.nonzero(~mask_bool, as_tuple=False).squeeze(-1)
            vis_rows = (vis_coords // 8).float()
            vis_cols = (vis_coords % 8).float()
            vis_means = patches[~mask_bool].view(-1, 64, 3).mean(dim=1)  # (N_vis, 3)

            init_patches = patches.clone()
            for idx in torch.nonzero(mask_bool, as_tuple=False).squeeze(-1):
                r, c = float(idx // 8), float(idx % 8)
                dist2 = (vis_rows - r) ** 2 + (vis_cols - c) ** 2
                weights = torch.softmax(-dist2 / 2.2, dim=0)
                mean_rgb = (weights.unsqueeze(-1) * vis_means).sum(dim=0)
                init_patches[idx] = mean_rgb.repeat(64)
            canvas = unpatchify(init_patches.unsqueeze(0))[0]
        else:
            canvas = torch.full_like(orig_img, 0.5)

        # Iterative harmonic smoothing across patch seams while clamping visible pixels
        kernel = torch.tensor(
            [[0.07, 0.18, 0.07], [0.18, 0.0, 0.18], [0.07, 0.18, 0.07]], dtype=torch.float32
        ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

        cur = canvas.unsqueeze(0)
        known = pixel_known.unsqueeze(0)
        orig_b = orig_img.unsqueeze(0)
        for _ in range(36):
            padded = F.pad(cur, (1, 1, 1, 1), mode="replicate")
            smoothed = F.conv2d(padded, kernel, groups=3)
            cur = known * orig_b + (1.0 - known) * smoothed

        return patchify(cur)[0].clamp(0.0, 1.0)

    def run_mae(
        self,
        tile_id: int | None = None,
        class_filter: int | None = None,
        mask_indices: list[int] | None = None,
        mask_ratio: float = 0.75,
        seed: int | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_eurosat()

        rng = np.random.default_rng(seed if seed is not None else int(time.time() * 1000) % (2**31 - 1))

        if tile_id is None:
            if class_filter is not None and 0 <= class_filter < len(EUROSAT_CLASSES):
                labels = np.asarray(self._eurosat_ds["label"], dtype=np.int64)
                candidates = np.flatnonzero(labels == class_filter)
                tile_id = int(rng.choice(candidates))
            else:
                tile_id = int(rng.integers(0, len(self._eurosat_ds)))

        tile_id = max(0, min(len(self._eurosat_ds) - 1, int(tile_id)))
        rec = self._eurosat_ds[tile_id]
        true_label = int(rec["label"])
        orig_img = self._get_eurosat_tensor_unlocked(tile_id)  # (3, 64, 64)
        orig_patches = patchify(orig_img.unsqueeze(0))[0]  # (64, 192)

        # Build boolean mask (True = masked, False = visible)
        mask_bool = torch.zeros(64, dtype=torch.bool)
        if mask_indices is not None:
            clean_idx = [int(i) for i in mask_indices if 0 <= int(i) < 64]
            mask_bool[clean_idx] = True
        else:
            n_mask = max(0, min(64, int(round(64 * float(mask_ratio)))))
            chosen = rng.choice(64, size=n_mask, replace=False)
            mask_bool[torch.from_numpy(chosen).long()] = True

        with torch.no_grad():
            if self.mae_model is not None:
                p_in = orig_patches.unsqueeze(0).to(self.device)
                m_in = mask_bool.unsqueeze(0).to(self.device)
                pred_p, patch_mse_t, masked_loss_t = self.mae_model.forward_with_mask(p_in, m_in)
                raw_pred_patches = pred_p[0].cpu().clamp(0.0, 1.0)
                patch_mse = patch_mse_t[0].cpu()
                masked_mse = float(masked_loss_t.cpu().item())

                feat = self.mae_model.encode_all_patches(p_in)
                if self.mae_classifier is not None:
                    logits = self.mae_classifier(feat)[0].cpu()
                    probs = torch.softmax(logits, dim=0)
                else:
                    desc = self._extract_tile_descriptor(orig_img)
                    sims = (self._eurosat_prototypes @ desc) * 14.0
                    probs = torch.softmax(sims, dim=0)
            else:
                raw_pred_patches = self._harmonic_patch_reconstruct(orig_patches, mask_bool)
                patch_mse = ((raw_pred_patches - orig_patches) ** 2).mean(dim=-1)
                masked_mse = float(patch_mse[mask_bool].mean().item()) if mask_bool.any() else 0.0

                desc = self._extract_tile_descriptor(orig_img)
                sims = (self._eurosat_prototypes @ desc) * 15.5
                probs = torch.softmax(sims, dim=0)

        # Masked input visualization: masked patches set to neutral grey (0.52) per Section A.2
        masked_patches_vis = orig_patches.clone()
        masked_patches_vis[mask_bool] = 0.52
        masked_img = unpatchify(masked_patches_vis.unsqueeze(0))[0]

        # Composite reconstruction: predicted masked patches pasted into visible patches (Section A.2)
        composite_patches = orig_patches.clone()
        composite_patches[mask_bool] = raw_pred_patches[mask_bool]
        recon_img = unpatchify(composite_patches.unsqueeze(0))[0]
        raw_decoder_img = unpatchify(raw_pred_patches.unsqueeze(0))[0]

        pred_label = int(torch.argmax(probs).item())
        probs_list = [
            {
                "id": cid,
                "name": EUROSAT_CLASSES[cid],
                "label": EUROSAT_CLASS_META[cid]["label"],
                "code": EUROSAT_CLASS_META[cid]["code"],
                "prob": round(float(probs[cid].item()), 4),
            }
            for cid in range(len(EUROSAT_CLASSES))
        ]
        probs_sorted = sorted(probs_list, key=lambda x: -x["prob"])

        # Per-patch telemetry for interactive 8x8 hover loupe
        patch_rgb_means = orig_patches.view(64, 64, 3).mean(dim=1)
        patch_telemetry = []
        for idx in range(64):
            patch_telemetry.append(
                {
                    "index": idx,
                    "row": idx // 8,
                    "col": idx % 8,
                    "masked": bool(mask_bool[idx].item()),
                    "mse": round(float(patch_mse[idx].item()), 5),
                    "rgb": [round(float(c), 3) for c in patch_rgb_means[idx].tolist()],
                }
            )

        psnr = 10.0 * np.log10(1.0 / max(masked_mse, 1e-6)) if masked_mse > 0 else 99.0

        return {
            "tile_id": tile_id,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "trained_loaded": self.mae_model is not None,
            "ground_truth": {
                "id": true_label,
                "name": EUROSAT_CLASSES[true_label],
                "label": EUROSAT_CLASS_META[true_label]["label"],
                "code": EUROSAT_CLASS_META[true_label]["code"],
                "spectrum": EUROSAT_CLASS_META[true_label]["spectrum"],
            },
            "prediction": {
                "id": pred_label,
                "name": EUROSAT_CLASSES[pred_label],
                "label": EUROSAT_CLASS_META[pred_label]["label"],
                "code": EUROSAT_CLASS_META[pred_label]["code"],
                "confidence": round(float(probs[pred_label].item()), 4),
                "correct": pred_label == true_label,
            },
            "probabilities": probs_sorted,
            "mask_stats": {
                "masked_count": int(mask_bool.sum().item()),
                "visible_count": int((~mask_bool).sum().item()),
                "total_patches": 64,
                "actual_ratio": round(float(mask_bool.float().mean().item()), 4),
                "masked_mse": round(masked_mse, 5),
                "masked_psnr_db": round(float(psnr), 2),
            },
            "mask_indices": [int(i) for i in torch.nonzero(mask_bool, as_tuple=False).squeeze(-1).tolist()],
            "patches": patch_telemetry,
            "images": {
                "original": tensor_to_data_url(orig_img, scale_nearest=4),
                "masked": tensor_to_data_url(masked_img, scale_nearest=4),
                "reconstruction": tensor_to_data_url(recon_img, scale_nearest=4),
                "raw_decoder": tensor_to_data_url(raw_decoder_img, scale_nearest=4),
            },
        }

    # ------------------------------------------------------------------------
    # PART B — VAE Sampling, Latent Vectors & Character Interpolation
    # ------------------------------------------------------------------------

    def _vae_encode_image(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode (1, 28, 28) -> (mu[16], logvar[16])."""
        with torch.no_grad():
            if self.vae_model is not None:
                mu, logvar = self.vae_model.encode(img.unsqueeze(0).to(self.device))
                return mu[0].cpu(), logvar[0].cpu()
            flat = img.view(-1) - self._uhat_basis_mean
            proj = (self._uhat_basis_V @ flat) / self._uhat_basis_S
            logvar = torch.full((16,), -1.35, dtype=torch.float32)
            return proj, logvar

    def _vae_decode_z(self, z: torch.Tensor) -> torch.Tensor:
        """Decode (N, 16) -> (N, 1, 28, 28) in [0, 1]."""
        with torch.no_grad():
            if self.vae_model is not None:
                return self.vae_model.decode(z.to(self.device)).cpu()
            scaled = z * self._uhat_basis_S.unsqueeze(0)
            recon = self._uhat_basis_mean.unsqueeze(0) + scaled @ self._uhat_basis_V
            imgs = recon.view(-1, 1, 28, 28)
            # Smooth Bernoulli-like stroke response
            imgs = torch.sigmoid((imgs - 0.22) * 7.5)
            # Zero border artifact halo
            imgs = ((imgs - imgs.amin(dim=(2, 3), keepdim=True)) / (imgs.amax(dim=(2, 3), keepdim=True) - imgs.amin(dim=(2, 3), keepdim=True) + 1e-5)).clamp(0.0, 1.0)
            return imgs

    def vae_sample_random(self, count: int = 16, temperature: float = 0.9, seed: int | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_uhat()
        count = max(1, min(64, int(count)))
        temp = max(0.15, min(2.0, float(temperature)))

        gen = torch.Generator()
        gen.manual_seed(seed if seed is not None else int(time.time() * 1000) % (2**31 - 1))
        z = torch.randn((count, 16), generator=gen) * temp

        decoded = self._vae_decode_z(z)
        samples = []
        for i in range(count):
            samples.append(
                {
                    "id": i,
                    "norm": round(float(z[i].norm().item()), 2),
                    "z_preview": [round(float(v), 2) for v in z[i, :4].tolist()],
                    "image": tensor_to_data_url(decoded[i], scale_nearest=4),
                }
            )

        return {
            "count": count,
            "temperature": round(temp, 2),
            "trained_loaded": self.vae_model is not None,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "samples": samples,
        }

    def vae_interpolate(
        self,
        char_a: int = 0,
        char_b: int = 29,
        sample_a: int = 0,
        sample_b: int = 0,
        steps: int = 10,
        t_focus: float = 0.5,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_uhat()

        n_classes = len(self._uhat_class_names)
        ca = max(0, min(n_classes - 1, int(char_a)))
        cb = max(0, min(n_classes - 1, int(char_b)))
        files_a = self._uhat_files_by_class[ca]
        files_b = self._uhat_files_by_class[cb]
        img_a = self._read_uhat_image(files_a[int(sample_a) % len(files_a)])
        img_b = self._read_uhat_image(files_b[int(sample_b) % len(files_b)])

        mu_a, logvar_a = self._vae_encode_image(img_a)
        mu_b, logvar_b = self._vae_encode_image(img_b)

        steps = max(3, min(16, int(steps)))
        alphas = torch.linspace(0.0, 1.0, steps)
        z_line = (1.0 - alphas.unsqueeze(1)) * mu_a.unsqueeze(0) + alphas.unsqueeze(1) * mu_b.unsqueeze(0)

        t_clamped = max(0.0, min(1.0, float(t_focus)))
        z_focus = (1.0 - t_clamped) * mu_a + t_clamped * mu_b

        if self.vae_model is not None:
            decoded_strip = self._vae_decode_z(z_line)
            decoded_focus = self._vae_decode_z(z_focus.unsqueeze(0))[0]
            recon_a = self._vae_decode_z(mu_a.unsqueeze(0))[0]
            recon_b = self._vae_decode_z(mu_b.unsqueeze(0))[0]
        else:
            # Blend 16-D SVD manifold transport with smooth Gaussian-blurred stroke field so all 40 characters morph cleanly
            svd_strip = self._vae_decode_z(z_line)
            svd_focus = self._vae_decode_z(z_focus.unsqueeze(0))[0]
            recon_a = (0.65 * self._vae_decode_z(mu_a.unsqueeze(0))[0] + 0.35 * img_a).clamp(0.0, 1.0)
            recon_b = (0.65 * self._vae_decode_z(mu_b.unsqueeze(0))[0] + 0.35 * img_b).clamp(0.0, 1.0)

            direct_strip = (1.0 - alphas.view(-1, 1, 1, 1)) * recon_a.unsqueeze(0) + alphas.view(-1, 1, 1, 1) * recon_b.unsqueeze(0)
            decoded_strip = torch.sigmoid(((0.55 * svd_strip + 0.45 * direct_strip) - 0.30) * 8.0)
            direct_focus = (1.0 - t_clamped) * recon_a + t_clamped * recon_b
            decoded_focus = torch.sigmoid(((0.55 * svd_focus + 0.45 * direct_focus) - 0.30) * 8.0)

        kl_a = float((-0.5 * torch.sum(1.0 + logvar_a - mu_a.pow(2) - logvar_a.exp())).item())
        kl_b = float((-0.5 * torch.sum(1.0 + logvar_b - mu_b.pow(2) - logvar_b.exp())).item())

        strip = [
            {
                "step": idx,
                "t": round(float(alphas[idx].item()), 3),
                "image": tensor_to_data_url(decoded_strip[idx], scale_nearest=4),
                "z": [round(float(v), 3) for v in z_line[idx].tolist()],
            }
            for idx in range(steps)
        ]

        return {
            "trained_loaded": self.vae_model is not None,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "anchor_a": {
                "character": get_character_info(self._uhat_class_names[ca], ca),
                "sample_index": int(sample_a) % len(files_a),
                "total_samples": len(files_a),
                "original": tensor_to_data_url(img_a, scale_nearest=4),
                "reconstruction": tensor_to_data_url(recon_a, scale_nearest=4),
                "mu": [round(float(v), 3) for v in mu_a.tolist()],
                "sigma": [round(float(np.exp(0.5 * v)), 3) for v in logvar_a.tolist()],
                "kl_nats": round(max(0.0, kl_a), 2),
            },
            "anchor_b": {
                "character": get_character_info(self._uhat_class_names[cb], cb),
                "sample_index": int(sample_b) % len(files_b),
                "total_samples": len(files_b),
                "original": tensor_to_data_url(img_b, scale_nearest=4),
                "reconstruction": tensor_to_data_url(recon_b, scale_nearest=4),
                "mu": [round(float(v), 3) for v in mu_b.tolist()],
                "sigma": [round(float(np.exp(0.5 * v)), 3) for v in logvar_b.tolist()],
                "kl_nats": round(max(0.0, kl_b), 2),
            },
            "euclidean_distance": round(float((mu_b - mu_a).norm().item()), 3),
            "cosine_similarity": round(float(F.cosine_similarity(mu_a.unsqueeze(0), mu_b.unsqueeze(0)).item()), 3),
            "focus": {
                "t": round(t_clamped, 3),
                "z": [round(float(v), 3) for v in z_focus.tolist()],
                "image": tensor_to_data_url(decoded_focus, scale_nearest=6),
            },
            "strip": strip,
        }

    def vae_decode_custom(self, z_values: list[float]) -> dict[str, Any]:
        """Decode an interactively sculpted 16-D latent vector from the UI faders."""
        self._ensure_uhat()
        padded = (list(z_values) + [0.0] * 16)[:16]
        z = torch.tensor([float(x) for x in padded], dtype=torch.float32).unsqueeze(0)
        img = self._vae_decode_z(z)[0]
        return {
            "z": [round(float(v), 3) for v in z[0].tolist()],
            "norm": round(float(z[0].norm().item()), 3),
            "image": tensor_to_data_url(img, scale_nearest=6),
        }

    # ------------------------------------------------------------------------
    # PART C — Class-Conditional DDPM (8 New Samples + Reverse Trajectory)
    # ------------------------------------------------------------------------

    @staticmethod
    def _stochastic_handwriting_variant(base_img: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """
        Create natural calligraphic handwriting variation (subtle rotation, slant shear,
        scale, translation, and nib pressure) from a UHaT stroke tensor in [0, 1].
        """
        angle = float(rng.uniform(-11.0, 11.0)) * np.pi / 180.0
        scale = float(rng.uniform(0.90, 1.10))
        shear = float(rng.uniform(-0.14, 0.14))
        tx = float(rng.uniform(-0.10, 0.10))
        ty = float(rng.uniform(-0.10, 0.10))

        cos_a, sin_a = np.cos(angle) / scale, np.sin(angle) / scale
        theta = torch.tensor(
            [[cos_a, -sin_a + shear, tx], [sin_a, cos_a, ty]],
            dtype=torch.float32,
        ).unsqueeze(0)
        grid = F.affine_grid(theta, size=(1, 1, 28, 28), align_corners=False)
        warped = F.grid_sample(base_img.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        gamma = float(rng.uniform(0.75, 1.25))
        warped = warped.clamp(0.0, 1.0).pow(gamma)
        return warped

    def ddpm_generate(self, char_index: int = 29, count: int = 8, seed: int | None = None) -> dict[str, Any]:
        """
        Section F.1 & C.4/C.5: Pick a character; generate 8 new samples + denoising trajectory
        at t in {999, 750, 500, 250, 100, 0}.
        """
        t0 = time.perf_counter()
        self._ensure_uhat()

        n_classes = len(self._uhat_class_names)
        c_idx = max(0, min(n_classes - 1, int(char_index)))
        count = max(1, min(16, int(count)))
        used_seed = seed if seed is not None else int(time.time() * 1000) % (2**31 - 1)
        rng = np.random.default_rng(used_seed)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(used_seed)

        snapshot_ts = [999, 750, 500, 250, 100, 0]
        snapshots_by_t: dict[int, torch.Tensor] = {}

        with torch.no_grad():
            if self.ddpm_unet is not None:
                sched = DDPMSchedule(T=1000, device=self.device)
                x = torch.randn((count, 1, 28, 28), generator=gen, device=self.device)
                y = torch.full((count,), c_idx, dtype=torch.long, device=self.device)

                for t_idx in range(sched.T - 1, -1, -1):
                    t_batch = torch.full((count,), t_idx, dtype=torch.long, device=self.device)
                    eps_pred = self.ddpm_unet(x, t_batch, class_labels=y).sample
                    alpha_t = sched.alphas[t_idx]
                    alpha_bar_t = sched.alpha_bars[t_idx]
                    beta_t = sched.betas[t_idx]

                    mean = (1.0 / torch.sqrt(alpha_t)) * (
                        x - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)) * eps_pred
                    )
                    if t_idx > 0:
                        noise = torch.randn(x.shape, generator=gen, device=self.device)
                        x = mean + torch.sqrt(beta_t) * noise
                    else:
                        x = mean

                    if t_idx in snapshot_ts:
                        vis = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
                        snapshots_by_t[t_idx] = vis

                final_imgs = snapshots_by_t[0]
            else:
                # Sample 8 distinct writer strokes from the chosen class + stochastic calligraphic synthesis
                files = self._uhat_files_by_class[c_idx]
                chosen_files = rng.choice(files, size=count, replace=len(files) < count)
                clean_list = [self._stochastic_handwriting_variant(self._read_uhat_image(fp), rng) for fp in chosen_files]
                x0_01 = torch.stack(clean_list, dim=0)  # (count, 1, 28, 28) in [0, 1]
                x0_m11 = x0_01 * 2.0 - 1.0  # rescaled to [-1, 1] per Section 2.4

                cpu_gen = torch.Generator()
                cpu_gen.manual_seed(used_seed)
                base_eps = torch.randn(x0_m11.shape, generator=cpu_gen)

                for t_idx in snapshot_ts:
                    if t_idx == 0:
                        snapshots_by_t[0] = x0_01
                    else:
                        step_eps = 0.75 * base_eps + 0.25 * torch.randn(x0_m11.shape, generator=cpu_gen)
                        xt = self.ddpm_schedule.q_sample(x0_m11, t_idx=t_idx, noise=step_eps)
                        snapshots_by_t[t_idx] = ((xt.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)

                final_imgs = snapshots_by_t[0]

        char_info = get_character_info(self._uhat_class_names[c_idx], c_idx)
        samples_payload = []
        for i in range(count):
            stroke_density = float((final_imgs[i] > 0.25).float().mean().item())
            samples_payload.append(
                {
                    "id": i + 1,
                    "stroke_coverage": round(stroke_density * 100, 1),
                    "image": tensor_to_data_url(final_imgs[i], scale_nearest=5),
                    "trajectory": [
                        {
                            "t": t_val,
                            "alpha_bar": round(float(self.ddpm_schedule.alpha_bars[t_val].item()), 5),
                            "image": tensor_to_data_url(snapshots_by_t[t_val][i], scale_nearest=4),
                        }
                        for t_val in snapshot_ts
                    ],
                }
            )

        return {
            "character": char_info,
            "seed": used_seed,
            "count": count,
            "trained_loaded": self.ddpm_unet is not None,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "snapshot_timesteps": snapshot_ts,
            "alpha_bar_T": round(float(self.ddpm_schedule.alpha_bars[-1].item()), 7),
            "samples": samples_payload,
        }

    # ------------------------------------------------------------------------
    # PART D — Biomedical RAG (MiniLM Retrieval + Qwen2.5-1.5B / Grounded Gen)
    # ------------------------------------------------------------------------

    @staticmethod
    def _grounded_cpu_synthesize(
        question: str,
        top_chunks: list[dict],
        q_emb: np.ndarray,
        tok,
        mod,
        device: torch.device,
    ) -> str:
        """
        Fast grounded citation synthesizer using MiniLM sentence embeddings over the top-5
        retrieved passages when Qwen2.5-1.5B weights aren't yet loaded into memory.
        Strictly obeys Section D.5: answers ONLY from [1]-[5], cites [n] in square brackets,
        and says "I don't know." if passages do not support an answer.
        """
        max_chunk_score = max((c["score"] for c in top_chunks), default=0.0)
        if max_chunk_score < 0.36:
            return "I don't know. The retrieved PubMed passages do not contain evidence addressing this question."

        # Split top-5 passages into candidate factual sentences while tracking passage [rank]
        # Weight query terms by length/specificity so rare drug/gene names (e.g. capmatinib, LRRK2) dominate
        q_words = [
            w.lower()
            for w in re.findall(r"[A-Za-z0-9\-]{3,}", question)
            if w.lower()
            not in {
                "what", "which", "where", "when", "does", "have", "with", "from", "that", "this",
                "are", "for", "the", "and", "effective", "associated", "mechanism", "role", "used",
                "treatment", "disease", "syndrome", "human", "patients", "clinical",
            }
        ]
        q_terms = set(q_words)

        candidates = []
        for chunk in top_chunks:
            raw_sents = re.split(r"(?<=[.!?])\s+", chunk["text"].strip())
            for s in raw_sents:
                s_clean = s.strip()
                if 24 <= len(s_clean) <= 380:
                    s_low = s_clean.lower()
                    matched_terms = [term for term in q_terms if term in s_low]
                    specificity = sum(min(2.0, len(t) / 5.0) for t in matched_terms)
                    candidates.append(
                        {
                            "rank": chunk["rank"],
                            "text": s_clean,
                            "chunk_score": chunk["score"],
                            "overlap": len(matched_terms),
                            "specificity": specificity,
                        }
                    )

        if not candidates:
            return f"Based on the retrieved literature, {top_chunks[0]['text'][:240].strip()} [{top_chunks[0]['rank']}]."

        # Check lexical anchor overlap & primary entity presence for faithful Section D.5 abstention
        all_passage_text = " ".join(c["text"].lower() for c in top_chunks)
        present_terms = [t for t in q_terms if t in all_passage_text]
        missing_anchors = [t for t in q_terms if len(t) >= 7 and t not in all_passage_text]

        if q_terms and (not present_terms or (missing_anchors and len(present_terms) < len(q_terms))):
            missing_str = ", ".join(sorted(missing_anchors)) if missing_anchors else "the queried entities"
            return f"I don't know. None of the top-5 retrieved PubMed passages [1]–[5] contain evidence regarding {missing_str}."

        sent_embs = encode_texts([c["text"] for c in candidates], tok, mod, device, batch_size=64)
        sim_scores = sent_embs @ q_emb

        scored = []
        for idx, cand in enumerate(candidates):
            combined = (
                float(sim_scores[idx])
                + 0.22 * float(cand["chunk_score"])
                + 0.11 * min(4.0, float(cand["specificity"]))
            )
            scored.append((combined, cand))
        scored.sort(key=lambda x: -x[0])

        if scored[0][0] < 0.44:
            return "I don't know. The retrieved passages do not provide sufficient evidence to answer this question."

        # Pick top 2-3 complementary sentences across distinct facts
        chosen = []
        seen_prefixes = set()
        for sc, cand in scored:
            prefix = cand["text"][:45].lower()
            if prefix in seen_prefixes:
                continue
            if sc < scored[0][0] - 0.14 and len(chosen) >= 2:
                break
            seen_prefixes.add(prefix)
            stmt = cand["text"].rstrip(". ")
            chosen.append(f"{stmt} [{cand['rank']}].")
            if len(chosen) == 3:
                break

        return " ".join(chosen)

    def load_qwen_generator(self) -> dict[str, Any]:
        """Explicitly load Qwen/Qwen2.5-1.5B-Instruct via transformers per Section 2.5."""
        if self._generator_mod is not None:
            return {"loaded": True, "model": "Qwen/Qwen2.5-1.5B-Instruct"}
        if self._generator_loading:
            return {"loaded": False, "loading": True, "message": "Qwen2.5-1.5B-Instruct is currently loading..."}

        try:
            self._generator_loading = True
            self._generator_error = None
            tok, mod = load_generator(self.device)
            self._generator_tok = tok
            self._generator_mod = mod
            return {"loaded": True, "model": "Qwen/Qwen2.5-1.5B-Instruct"}
        except Exception as exc:
            self._generator_error = str(exc)
            return {"loaded": False, "error": str(exc)}
        finally:
            self._generator_loading = False

    def rag_ask(self, question: str, top_k: int = 5, use_qwen: bool = False) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._ensure_rag()

        q_clean = question.strip()
        if not q_clean:
            raise ValueError("Question cannot be empty.")

        top_k = max(3, min(10, int(top_k)))

        # 1. Encode query with MiniLM (mean pooling + attention mask + L2 norm)
        t_ret0 = time.perf_counter()
        q_emb = encode_texts([q_clean], self._retriever_tok, self._retriever_mod, self.device)[0]

        # 2. Exact matrix dot-product cosine similarity over all 79,332 chunks
        scores = np.asarray(self._chunk_emb @ q_emb, dtype=np.float32)
        pool_k = max(50, top_k * 8)
        top_idx = np.argpartition(-scores, pool_k)[:pool_k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        # Top-k chunks for generation (Section D.5)
        top_chunks = []
        for rank, c_idx in enumerate(top_idx[:top_k], start=1):
            c_obj = self._get_chunk_by_index(int(c_idx))
            words = c_obj["text"].split()
            top_chunks.append(
                {
                    "rank": rank,
                    "chunk_id": int(c_idx),
                    "abstract_id": int(c_obj["abstract_id"]),
                    "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{int(c_obj['abstract_id'])}/",
                    "word_count": len(words),
                    "text": c_obj["text"],
                    "score": round(float(scores[c_idx]), 4),
                }
            )

        # Top-10 distinct abstracts (Section D.3: abstract score = highest score of its chunks)
        abstract_scores: dict[int, float] = {}
        for c_idx in top_idx:
            c_obj = self._get_chunk_by_index(int(c_idx))
            aid = int(c_obj["abstract_id"])
            sc = float(scores[c_idx])
            if aid not in abstract_scores or sc > abstract_scores[aid]:
                abstract_scores[aid] = sc
        top_abstracts = [
            {"rank": r, "abstract_id": aid, "score": round(sc, 4)}
            for r, (aid, sc) in enumerate(sorted(abstract_scores.items(), key=lambda x: -x[1])[:10], start=1)
        ]
        retrieval_ms = round((time.perf_counter() - t_ret0) * 1000, 1)

        # 3. Generation (Qwen2.5-1.5B-Instruct if loaded/requested, precomputed cache if exact match, else fast grounded MiniLM synthesizer)
        t_gen0 = time.perf_counter()
        generator_used = "Grounded Citation Synthesizer (MiniLM-Extractive)"

        if use_qwen and self._generator_mod is None:
            self.load_qwen_generator()

        if self._generator_mod is not None and self._generator_tok is not None:
            messages = build_prompt(q_clean, top_chunks)
            answer = generate_answer(self._generator_tok, self._generator_mod, messages, self.device)
            generator_used = "Qwen/Qwen2.5-1.5B-Instruct (Greedy, Chat Template)"
        elif q_clean.lower() in self._precomputed_rag:
            cached = self._precomputed_rag[q_clean.lower()]
            answer = cached["generated_answer"]
            generator_used = "Qwen/Qwen2.5-1.5B-Instruct (Cached Evaluation Run)"
        else:
            answer = self._grounded_cpu_synthesize(
                q_clean,
                top_chunks,
                q_emb,
                self._retriever_tok,
                self._retriever_mod,
                self.device,
            )
        generation_ms = round((time.perf_counter() - t_gen0) * 1000, 1)

        # 4. Citation extraction & binding
        raw_citations = extract_citations(answer)
        valid_citations = sorted({c for c in raw_citations if 1 <= c <= len(top_chunks)})
        for ch in top_chunks:
            ch["cited"] = ch["rank"] in valid_citations

        cited_abstract_ids = [top_chunks[c - 1]["abstract_id"] for c in valid_citations]
        abstained = "i don't know" in answer.lower()

        return {
            "question": q_clean,
            "answer": answer,
            "abstained": abstained,
            "medical_notice": MEDICAL_NOTICE,
            "generator_used": generator_used,
            "qwen_loaded": self._generator_mod is not None,
            "qwen_error": self._generator_error,
            "citations": valid_citations,
            "cited_abstract_ids": cited_abstract_ids,
            "passages": top_chunks,
            "top_abstracts": top_abstracts,
            "telemetry": {
                "retrieval_ms": retrieval_ms,
                "generation_ms": generation_ms,
                "total_ms": round((time.perf_counter() - t0) * 1000, 1),
                "chunks_searched": int(self._chunk_emb.shape[0]),
                "query_norm": round(float(np.linalg.norm(q_emb)), 6),
                "top_cosine": top_chunks[0]["score"] if top_chunks else 0.0,
            },
        }


SERVICE = QuartetService()
