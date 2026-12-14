import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from starter.bioasq import load_corpus,load_questions
from part_d_rag.embed import load_chunks,load_encoder,encode,INDEX_FILE
def find_abstracts_starting(chunks):
    """Find all the abstracts starting points in all the ids"""
    ids=np.array([c["abstract_id"] for c in chunks])
    starts=np.flatnonzero(np.concatenate(([True],ids[1:]!=ids[:-1])))
    #starts=[ the indices at with a new chunk starts ]
    abstract_ids=ids[starts]
    assert len(set(abstract_ids).tolist())==len(abstract_ids), "chunks are not contigous" #saftey net
    return starts,abstract_ids
def rank_abstracts(Q,E,abstract_ids,k=20):
     