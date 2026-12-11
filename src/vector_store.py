from typing import Dict, List
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class FAISSVectorStore:
    """
    Manages Sentence-Transformer embeddings and a FAISS cosine-similarity index.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.embedder = SentenceTransformer(model_name)
        self.index = None
        self.documents: List[Dict] = []

    def build_index(self, documents: List[Dict]) -> None:
        """Encode document texts with L2 normalization and store in FAISS IndexFlatIP."""
        if not documents:
            raise ValueError("Cannot build vector index from an empty document list.")

        self.documents = documents
        texts = [doc["text"] for doc in documents]

        embeddings = self.embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        dimension = embeddings.shape[1]
        # Inner product on L2-normalized vectors equals exact cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> List[Dict]:
        """
        Retrieve the top-k most semantically similar records above min_score.
        """
        if self.index is None or not self.documents:
            raise RuntimeError("Vector index has not been built yet.")

        query_vec = self.embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        k = min(top_k, len(self.documents))
        scores, indices = self.index.search(query_vec, k)

        results: List[Dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            sim_score = float(score)
            if sim_score >= min_score:
                doc = self.documents[idx]
                results.append(
                    {
                        "doc_id": doc["doc_id"],
                        "row_index": doc["row_index"],
                        "text": doc["text"],
                        "metadata": doc["metadata"],
                        "similarity_score": round(sim_score, 4),
                    }
                )

        return results