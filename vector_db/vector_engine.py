import numpy as np
import faiss
import pickle
import math
from pathlib import Path
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple, Optional
from config import config


class HybridVectorStore:
    """FAISS dense + BM25 sparse hybrid vector store with optional ChromaDB support."""

    def __init__(self, embedding_model_name: str = None, use_chroma: bool = False):
        model_name = embedding_model_name or config.models.embedding_model_name
        self.encoder = SentenceTransformer(model_name)
        self.dimension = self.encoder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dimension)
        self.documents: List[Dict[str, Any]] = []

        # BM25 structures
        self._inverted_index: Dict[str, Dict[int, float]] = defaultdict(dict)
        self._doc_lengths: List[int] = []
        self._idf_cache: Dict[str, float] = {}
        self._k1 = 1.5
        self._b = 0.75

        # Optional ChromaDB
        self._chroma_collection = None
        if use_chroma:
            self._init_chroma()

    def _init_chroma(self):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=str(config.paths.chroma_dir))
            self._chroma_collection = client.get_or_create_collection("rag_docs")
        except Exception:
            pass

    def recursive_chunk_text(self, text: str, max_chunk_size: int = None,
                             overlap: int = None) -> List[str]:
        max_chunk_size = max_chunk_size or config.rag.chunk_size
        overlap = overlap or config.rag.chunk_overlap
        words = text.split()
        if not words:
            return []
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + max_chunk_size])
            chunks.append(chunk)
            i += max_chunk_size - overlap
        return chunks

    def _tokenize(self, text: str) -> List[str]:
        return [w.lower() for w in text.split() if w.isalpha()]

    def _build_bm25_index(self, doc_idx: int, text: str):
        tokens = self._tokenize(text)
        self._doc_lengths.append(len(tokens))
        tf: Dict[str, int] = defaultdict(int)
        for token in tokens:
            tf[token] += 1
        for token, count in tf.items():
            self._inverted_index[token][doc_idx] = count

    def _compute_idf(self, term: str) -> float:
        if term not in self._idf_cache:
            n_docs = len(self.documents)
            df = len(self._inverted_index.get(term, {}))
            self._idf_cache[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
        return self._idf_cache[term]

    def _compute_bm25_scores(self, query: str, top_k: int) -> List[Tuple[int, float]]:
        if not self.documents:
            return []
        query_terms = self._tokenize(query)
        avg_dl = sum(self._doc_lengths) / max(len(self._doc_lengths), 1)
        scores: Dict[int, float] = defaultdict(float)
        for term in query_terms:
            idf = self._compute_idf(term)
            for doc_idx, tf in self._inverted_index.get(term, {}).items():
                dl = self._doc_lengths[doc_idx] if doc_idx < len(self._doc_lengths) else avg_dl
                num = tf * (self._k1 + 1)
                denom = tf + self._k1 * (1 - self._b + self._b * dl / max(avg_dl, 1))
                scores[doc_idx] += idf * num / max(denom, 1e-10)
        return sorted(scores.items(), key=lambda x: -x[1])[:top_k]

    def add_documents(self, text_collection: List[Dict[str, Any]]):
        chunks_to_embed = []
        for doc in text_collection:
            chunks = self.recursive_chunk_text(doc["text"])
            for chunk in chunks:
                if chunk.strip():
                    chunks_to_embed.append({"text": chunk, "metadata": doc.get("metadata", {})})

        if not chunks_to_embed:
            return

        texts = [c["text"] for c in chunks_to_embed]
        embeddings = self.encoder.encode(texts, convert_to_numpy=True,
                                         show_progress_bar=False, batch_size=64)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)

        start_idx = len(self.documents)
        self.documents.extend(chunks_to_embed)
        for i, chunk in enumerate(chunks_to_embed):
            self._build_bm25_index(start_idx + i, chunk["text"])

        # Add to Chroma if available
        if self._chroma_collection is not None:
            try:
                self._chroma_collection.add(
                    documents=texts,
                    metadatas=[c["metadata"] for c in chunks_to_embed],
                    ids=[str(start_idx + i) for i in range(len(chunks_to_embed))]
                )
            except Exception:
                pass

    def search_dense(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        top_k = top_k or config.rag.similarity_top_k
        if self.index.ntotal == 0:
            return []
        q_vec = self.encoder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(q_vec)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q_vec, k)
        return [(self.documents[idx], float(score))
                for score, idx in zip(scores[0], indices[0]) if idx != -1]

    def search_sparse(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        top_k = top_k or config.rag.similarity_top_k
        bm25_results = self._compute_bm25_scores(query, top_k)
        return [(self.documents[idx], score) for idx, score in bm25_results
                if idx < len(self.documents)]

    def search_hybrid(self, query: str, top_k: int = None) -> List[Tuple[Dict, float]]:
        top_k = top_k or config.rag.similarity_top_k
        rrf_k = config.rag.rrf_k
        dense_w = config.rag.dense_weight
        sparse_w = config.rag.sparse_weight

        dense = self.search_dense(query, top_k * 2)
        sparse = self.search_sparse(query, top_k * 2)

        # Build doc → hash mapping for dedup
        def doc_key(doc: Dict) -> str:
            return doc["text"][:100]

        dense_rank = {doc_key(d): i + 1 for i, (d, _) in enumerate(dense)}
        sparse_rank = {doc_key(d): i + 1 for i, (d, _) in enumerate(sparse)}

        all_keys: Dict[str, Dict] = {}
        for d, _ in dense + sparse:
            all_keys[doc_key(d)] = d

        rrf_scores: Dict[str, float] = {}
        for key in all_keys:
            dr = dense_rank.get(key, top_k * 10)
            sr = sparse_rank.get(key, top_k * 10)
            rrf_scores[key] = dense_w / (rrf_k + dr) + sparse_w / (rrf_k + sr)

        ranked = sorted(rrf_scores.items(), key=lambda x: -x[1])[:top_k]
        return [(all_keys[k], score) for k, score in ranked]

    def search_multi_query(self, queries: List[str], top_k: int = None) -> List[Tuple[Dict, float]]:
        top_k = top_k or config.rag.similarity_top_k
        seen: Dict[str, Tuple[Dict, float]] = {}
        for q in queries:
            for doc, score in self.search_hybrid(q, top_k):
                key = doc["text"][:100]
                if key not in seen or score > seen[key][1]:
                    seen[key] = (doc, score)
        ranked = sorted(seen.values(), key=lambda x: -x[1])
        return ranked[:top_k]

    def save(self, path: str = None):
        save_dir = Path(path or config.paths.vector_store_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(save_dir / "faiss.index"))
        with open(save_dir / "store.pkl", "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "inverted_index": dict(self._inverted_index),
                "doc_lengths": self._doc_lengths,
                "idf_cache": self._idf_cache,
            }, f)

    def load(self, path: str = None):
        save_dir = Path(path or config.paths.vector_store_dir)
        self.index = faiss.read_index(str(save_dir / "faiss.index"))
        with open(save_dir / "store.pkl", "rb") as f:
            data = pickle.load(f)
        self.documents = data["documents"]
        self._inverted_index = defaultdict(dict, data["inverted_index"])
        self._doc_lengths = data["doc_lengths"]
        self._idf_cache = data["idf_cache"]

    def get_stats(self) -> Dict[str, Any]:
        return {
            "num_chunks": len(self.documents),
            "index_vectors": self.index.ntotal,
            "embedding_dim": self.dimension,
            "unique_terms": len(self._inverted_index),
        }
