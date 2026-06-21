import time
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Any, Optional


class EmbeddingEngine:
    """Multi-model embedding engine supporting MiniLM, MPNet, BGE Large, E5 Large, Instructor."""

    AVAILABLE_MODELS: Dict[str, str] = {
        "minilm": "sentence-transformers/all-MiniLM-L6-v2",
        "mpnet": "sentence-transformers/all-mpnet-base-v2",
        "bge_large": "BAAI/bge-large-en-v1.5",
        "e5_large": "intfloat/e5-large-v2",
        "instructor": "hkunlp/instructor-xl",
    }

    QUERY_PREFIXES: Dict[str, str] = {
        "e5_large": "query: ",
        "instructor": "Represent the question for retrieving relevant documents: ",
    }

    def __init__(self, default_model: str = "bge_large"):
        self._cache: Dict[str, SentenceTransformer] = {}
        self.default_model = default_model
        self.load_model(default_model)

    def load_model(self, model_name: str) -> SentenceTransformer:
        if model_name not in self._cache:
            checkpoint = self.AVAILABLE_MODELS.get(model_name, model_name)
            self._cache[model_name] = SentenceTransformer(checkpoint)
        return self._cache[model_name]

    def encode(self, texts: List[str], model_name: str = None,
               normalize: bool = True) -> np.ndarray:
        name = model_name or self.default_model
        model = self.load_model(name)
        embeddings = model.encode(texts, convert_to_numpy=True,
                                  show_progress_bar=False, batch_size=64)
        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.maximum(norms, 1e-10)
        return embeddings

    def encode_query(self, query: str, model_name: str = None) -> np.ndarray:
        name = model_name or self.default_model
        prefix = self.QUERY_PREFIXES.get(name, "")
        return self.encode([prefix + query], model_name=name)[0]

    def compare_models(self, texts: List[str], query: str,
                       models_to_compare: List[str] = None) -> List[Dict[str, Any]]:
        models = models_to_compare or ["minilm", "mpnet", "bge_large"]
        results = []
        for name in models:
            try:
                t0 = time.perf_counter()
                doc_embs = self.encode(texts, model_name=name)
                q_emb = self.encode_query(query, model_name=name).reshape(1, -1)
                latency = round((time.perf_counter() - t0) * 1000, 2)
                sims = cosine_similarity(q_emb, doc_embs)[0]
                results.append({
                    "model": name,
                    "checkpoint": self.AVAILABLE_MODELS.get(name, name),
                    "latency_ms": latency,
                    "embedding_dim": doc_embs.shape[1],
                    "top_match_score": round(float(sims.max()), 4),
                    "avg_similarity": round(float(sims.mean()), 4),
                })
            except Exception as e:
                results.append({"model": name, "error": str(e)})
        return results

    def evaluate_retrieval_quality(self, texts: List[str], queries: List[str],
                                   ground_truth_indices: List[int],
                                   model_name: str = None) -> Dict[str, float]:
        name = model_name or self.default_model
        doc_embs = self.encode(texts, model_name=name)
        recall_1, recall_5 = 0, 0
        for i, query in enumerate(queries):
            q_emb = self.encode_query(query, model_name=name).reshape(1, -1)
            sims = cosine_similarity(q_emb, doc_embs)[0]
            ranked = np.argsort(-sims)
            gt = ground_truth_indices[i]
            if ranked[0] == gt:
                recall_1 += 1
            if gt in ranked[:5]:
                recall_5 += 1
        n = max(len(queries), 1)
        return {
            "recall@1": round(recall_1 / n, 4),
            "recall@5": round(recall_5 / n, 4),
            "model": name,
        }
