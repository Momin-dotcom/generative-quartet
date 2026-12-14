import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from starter.bioasq import load_corpus,load_questions
from part_d_rag.embed import load_chunks,load_encoder,encode,INDEX_FILE
def find_abstracts_starting(chunks):
    ids=np.array([c["abstract_id"] for c in chunks])
    starts=np.flatnonzero(np.concatenate(([True],ids[1:]!=ids[:-1])))/