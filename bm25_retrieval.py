
from rank_bm25 import BM25Okapi

class BM25Retriever:
    def __init__(self, documents):
        self.documents = documents
        self.tokenized_docs = [doc["text"].split() for doc in documents]
        self.bm25 = BM25Okapi(self.tokenized_docs)

    def search(self, query, top_k=10):
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(self.documents, scores),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]

        return [
            {
                "title": doc["title"],
                "text": doc["text"],
                "source": doc["source"],
                "score": float(score)
            }
            for doc, score in ranked
        ]
