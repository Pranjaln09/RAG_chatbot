import numpy as np
import faiss
import json
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple

class HybridVectorStore:
    def __init__(self, embedding_model_name: str = "BAAI/bge-large-en-v1.5"):
        self.encoder = SentenceTransformer(embedding_model_name)
        self.dimension = self.encoder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatIP(self.dimension) # Inner Product for Cosine Similarity on Normalized Vectors
        self.documents: List[Dict[str, Any]] = []
        self.bm25_corpus: List[List[str]] = []

    def recursive_chunk_text(self, text: str, max_chunk_size: int = 500, overlap: int = 50) -> List[str]:
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + max_chunk_size])
            chunks.append(chunk)
            i += max_chunk_size - overlap
        return chunks

    def add_documents(self, text_collection: List[Dict[str, Any]]):
        chunks_to_embed = []
        for doc in text_collection:
            chunks = self.recursive_chunk_text(doc["text"])
            for chunk in chunks:
                chunks_to_embed.append({
                    "text": chunk,
                    "metadata": doc.get("metadata", {})
                })
        
        if not chunks_to_embed:
            return
            
        texts = [c["text"] for c in chunks_to_embed]
        embeddings = self.encoder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        faiss.normalize_L2(embeddings)
        
        self.index.add(embeddings)
        self.documents.extend(chunks_to_embed)

    def search_dense(self, query: str, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        query_vector = self.encoder.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vector)
        scores, indices = self.index.search(query_vector, top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.documents):
                results.append((self.documents[idx], float(score)))
        return results