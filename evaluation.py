
import numpy as np

def mrr_at_k(relevant_docs, retrieved_docs, k=10):
    for i, doc in enumerate(retrieved_docs[:k]):
        if doc in relevant_docs:
            return 1 / (i + 1)
    return 0

def average_precision(relevant_docs, retrieved_docs, k=10):
    hits = 0
    score = 0

    for i, doc in enumerate(retrieved_docs[:k]):
        if doc in relevant_docs:
            hits += 1
            score += hits / (i + 1)

    if hits == 0:
        return 0

    return score / len(relevant_docs)

def ndcg_at_k(relevant_docs, retrieved_docs, k=10):
    dcg = 0

    for i, doc in enumerate(retrieved_docs[:k]):
        if doc in relevant_docs:
            dcg += 1 / np.log2(i + 2)

    ideal = sum([
        1 / np.log2(i + 2)
        for i in range(min(len(relevant_docs), k))
    ])

    return dcg / ideal if ideal > 0 else 0
