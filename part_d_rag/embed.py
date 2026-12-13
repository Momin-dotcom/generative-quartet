import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNKS_FILE = "checkpoints/rag/chunks.jsonl"
INDEX_FILE = "checkpoints/rag/chunk_emb.npy"


def load_chunks():
    """loads the chunk line by line into the list (each line is a dictionary)"""
    chunks = []
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def load_encoder(device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model = model.to(device)
    model.eval()
    return tokenizer, model


def encode(texts, tokenizer, model, device, batch_size=128):
    """Encode texts using mean pooling over last hidden states with attention mask, then L2-normalize."""
    order = np.argsort([len(t) for t in texts])
    result = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            ids = order[i:i + batch_size]
            batch_texts = [texts[j] for j in ids]