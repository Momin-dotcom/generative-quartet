import json 
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"# model used
CHUNKS_FILE = "checkpoints/rag/chunks.jsonl" # made by chunk.py
INDEX_FILE = "checkpoints/rag/chunk_emb.npy" 
def load_chunks():
    """loads the chunk line by line into the list (each line is a dictionary)"""
    chunks=[]
    with open(CHUNKS_FILE,encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks
def load_encoder(device):
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
    model=AutoModel.from_pretrained(MODEL_NAME)
    model=model.to(device)
    model.eval()
    return tokenizer, model
def encode(texts,tokenizer,model,device,batch_size=128):
    order=np.argsort([len(t) for t in texts])
    result=np.zeros((len(texts),model.config.hidden_size),dtype=np.float32)
    with torch.no_grad():
        for i in range(0,len(texts),batch_size):#from 0 to total no of chunks with jumpsize of batch_size
            ids=order[i:i+batch_size]# ids is a list containing texts of batch size
            batch_texts=[texts[j] for j in ids]# makes a list of all the texts in a batch
            batch=tokenizer(batch_texts,padding=True,truncation=True,max_length=256,return_tensors="pt").to(device)
            # Truncate long texts to max_length, output PyTorch tensors beacuse the model expects pytorch tensors
            token_vectors=model(**batch).last_hidden_state #**batch unpacks the dictionary and .last_hid_st takes that respective field out of the output obj
            mask=batch["attention_mask"].unsqueeze(-1).float()#changes the shape of attention mask from [batch,tokens] to [batch,tokens,1]
            