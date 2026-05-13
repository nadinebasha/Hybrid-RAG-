
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class SemanticRetriever:
    def __init__(self, documents):
        self.documents = documents

        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        self.texts = [doc["text"] for doc in documents]

        self.embeddings = self.model.encode(
            self.texts,
            convert_to_numpy=True
        )

        dimension = self.embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(self.embeddings.astype(np.float32))

    def search(self, query, top_k=10):
        query_embedding = self.model.encode([query])

        distances, indices = self.index.search(
            np.array(query_embedding).astype(np.float32),
            top_k
        )

        results = []

        for idx, dist in zip(indices[0], distances[0]):
            results.append({
                "title": self.documents[idx]["title"],
                "text": self.documents[idx]["text"],
                "source": self.documents[idx]["source"],
                "score": float(dist)
            })

        return results
