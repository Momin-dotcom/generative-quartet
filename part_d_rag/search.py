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
    assert len(set(abstract_ids.tolist()))==len(abstract_ids), "chunks are not contiguous" #safety net
    return starts,abstract_ids
def rank_abstracts(Q,E,starts,abstract_ids,k=20):
    chunk_scores=Q@E.T #matrix multiplication of question and chunk vector
    abstract_scores=np.maximum.reduceat(chunk_scores,starts,axis=1)# an abstract gets the similarity score which is best among its chunks
    top_positions=np.argsort(-abstract_scores,axis=1)[ : , :k]#makes a list of the 20 indices with highest scores
    return abstract_ids[top_positions].tolist()
def hit_and_recall(rankings,relevents,k):
    hits,recalls=[],[]
    for ranked,relevent in zip(rankings,relevents):
        relevent=set(relevent)
        found=len(set(ranked[ :k])&relevent)
        hits.append(1.0 if found>=1 else 0.0)
        recalls.append(found/min(k,len(relevent)))
    return float(np.mean(hits)),float(np.mean(recalls)) 
def mrr_10(rankings,relevents):
    scores=[]
    for ranked,relevent in zip(rankings,relevents):
        relevent=set(relevent)
        value=0.0
        for position,abstract_id in enumerate(ranked[ :20]):
            if abstract_id in relevent:
                value=1.0/(position+1)
                break
        scores.append(value)
    return float(np.mean(scores))
def perfect_retriever_check(relevants):
    fake_rankings = []
    for relevant in relevants:
        dummy_ids = [-(i + 1) for i in range(20)]       # ids that are never relevant
        fake_rankings.append(list(relevant) + dummy_ids)
    for k in (1, 5, 10):
        hit, recall = hit_and_recall(fake_rankings, relevants, k)
        assert abs(hit - 1) < 1e-9 and abs(recall - 1) < 1e-9, "metric code is wrong"
    assert abs(mrr_10(fake_rankings, relevants) - 1) < 1e-9, "MRR code is wrong"
    print("Perfect-retriever check passed: Hit@k = Recall@k = MRR@10 = 1")
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    corpus = load_corpus()
    questions = load_questions("test", corpus)
    relevants = [q["relevant_ids"] for q in questions]
    chunks = load_chunks()
    E = np.load(INDEX_FILE)
    starts, abstract_ids = find_abstracts_starting(chunks)
    print("E shape:", E.shape, "| abstracts:", len(abstract_ids), "| questions:", len(questions))

    tokenizer, model = load_encoder(device)
    Q = encode([q["question"] for q in questions], tokenizer, model, device)
    print("Q shape:", Q.shape)
    rankings = rank_abstracts(Q, E, starts, abstract_ids, k=20)
    perfect_retriever_check(relevants)
    table4 = {}
    for k in (1, 5, 10):
        hit, recall = hit_and_recall(rankings, relevants, k)
        table4["Hit@" + str(k)] = hit
        table4["Recall@" + str(k)] = recall
    table4["MRR@10"] = mrr_10(rankings, relevants)
    print()
    print("Table 4")
    for name, value in table4.items():
        print(" ", name, "=", round(value, 4))
    with open("results/table4_retrieval.json", "w") as f:
        json.dump(table4, f, indent=2)
    # Figure 4: Recall@k for k = 1..20
    ks = list(range(1, 21))
    recalls = [hit_and_recall(rankings, relevants, k)[1] for k in ks]
    plt.figure(figsize=(5, 3.5))
    plt.plot(ks, recalls, marker="o")
    plt.xlabel("k")
    plt.ylabel("Recall@k")
    plt.title("Retrieval Recall@k (BioASQ test)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig4_recall_at_k.png", dpi=150)
    # Questions where NO relevant abstract is in the top 10 (needed for analysis E.6)
    failures = []
    for q, ranked in zip(questions, rankings):
        if len(set(ranked[:10]) & set(q["relevant_ids"])) == 0:
            failures.append({"qid": q["qid"], "question": q["question"],
                             "relevant_ids": q["relevant_ids"], "top10": ranked[:10]})
    with open("results/retrieval_failures.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=1, ensure_ascii=False)
    print()
    print("Questions with no relevant abstract in the top 10:", len(failures), "of", len(questions))