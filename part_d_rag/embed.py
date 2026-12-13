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
            batch=tokenizer(batch_texts,padding=True,truncation=True,max_length=256,return_tensors="pt").to(device)
            #batch of 128 chunks is getting tokenized
            token_vectors=model(**batch).last_hidden_state #last hidden state of the transformer layer of the model for that specific batch in the loop (batch,tokens,384)
            mask=batch("attention_mask").unsqueeze(-1),float()
            ### this line picks the attention mask of the batch (batch, tokens) 
            # adds 1 in the dimension (batch,tokens,1) 
            # this lets pytorch to multiply token vectors (batch,tokens,384) to attention mask
            # this multiplication zeros out the token vectors which get multiplied by mask 0
            summed=(token_vectors*mask).sum(dim=1)#adding the tokens of the resultant vector
            counts=mask.sum(dim=1).clamp(min=1e-9)             
            mean_vectors=summed/counts
            mean_vectors=F.normalize(mean_vectors,p=2,dim=1)