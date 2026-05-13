
from collections import defaultdict

class HybridRetriever:
    def __init__(self, bm25, semantic):
        self.bm25 = bm25
        self.semantic = semantic

    def reciprocal_rank_fusion(self, bm25_results, semantic_results, k=60):
        scores = defaultdict(float)
        docs = {}

        for rank, result in enumerate(bm25_results):
            doc_id = result["text"]
            scores[doc_id] += 1 / (k + rank + 1)
            docs[doc_id] = result

        for rank, result in enumerate(semantic_results):
            doc_id = result["text"]
            scores[doc_id] += 1 / (k + rank + 1)
            docs[doc_id] = result

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [docs[doc_id] for doc_id, _ in ranked]

    def search(self, query, top_k=5):
        bm25_results = self.bm25.search(query, top_k=top_k)
        semantic_results = self.semantic.search(query, top_k=top_k)

        fused = self.reciprocal_rank_fusion(
            bm25_results,
            semantic_results
        )

        return fused[:top_k]
