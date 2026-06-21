import re
import torch
import requests
import numpy as np
from sentence_transformers import CrossEncoder
from typing import List, Dict, Any, Optional, Tuple
from config import config
from vector_db.vector_engine import HybridVectorStore


class AdvancedRAGEngine:
    """State-of-the-art RAG pipeline: query understanding → retrieval → reranking → generation."""

    INTENT_KEYWORDS = {
        "factual": ["what is", "who is", "when did", "where is", "define", "explain"],
        "analytical": ["why", "how does", "analyze", "compare", "evaluate", "impact"],
        "comparative": ["difference", "versus", "vs", "compare", "better", "worse"],
        "conversational": ["tell me", "can you", "would you", "help me", "i need"],
    }

    def __init__(self, vector_store: HybridVectorStore):
        self.vector_store = vector_store
        try:
            self.reranker = CrossEncoder(config.models.reranker_model_name)
        except Exception:
            self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    # ── Query Understanding ────────────────────────────────────────────────

    def detect_intent(self, query: str) -> str:
        q_lower = query.lower()
        for intent, keywords in self.INTENT_KEYWORDS.items():
            if any(kw in q_lower for kw in keywords):
                return intent
        return "factual"

    def classify_query(self, query: str) -> Dict[str, Any]:
        q_lower = query.lower()
        words = q_lower.split()
        question_starters = {"what": "what", "who": "who", "why": "why",
                             "when": "when", "how": "how", "where": "where"}
        q_type = question_starters.get(words[0] if words else "", "other")
        return {
            "intent": self.detect_intent(query),
            "complexity": "complex" if len(words) > 15 else "simple",
            "has_negation": any(neg in q_lower for neg in ["not", "no", "never", "without"]),
            "question_type": q_type,
            "word_count": len(words),
        }

    def expand_query(self, query: str) -> List[str]:
        variants = [query]
        q_lower = query.lower()
        # Synonym-style expansions using simple heuristics
        if q_lower.startswith("what is "):
            concept = query[8:]
            variants.append(f"define {concept}")
            variants.append(f"explain {concept}")
        elif q_lower.startswith("how to "):
            task = query[7:]
            variants.append(f"steps to {task}")
            variants.append(f"guide for {task}")
        else:
            variants.append(f"information about {query}")
        return variants[:3]

    def rewrite_query(self, query: str, conversation_context: str = "") -> str:
        cleaned = re.sub(r"\s+", " ", query.strip())
        if not conversation_context:
            return cleaned
        # Resolve common pronouns using last mentioned noun from context
        pronouns = ["it", "this", "that", "they", "them", "those"]
        words = cleaned.lower().split()
        if words and words[0] in pronouns:
            ctx_words = conversation_context.lower().split()
            nouns = [w for w in ctx_words if len(w) > 4 and w.isalpha()]
            if nouns:
                cleaned = f"{nouns[-1]} {cleaned}"
        return cleaned

    # ── Retrieval ─────────────────────────────────────────────────────────

    def retrieve(self, query: str, strategy: str = "hybrid") -> List[Tuple[Dict, float]]:
        top_k = config.rag.similarity_top_k
        if strategy == "dense":
            return self.vector_store.search_dense(query, top_k)
        elif strategy == "sparse":
            return self.vector_store.search_sparse(query, top_k)
        elif strategy == "multi_query":
            variants = self.expand_query(query)
            return self.vector_store.search_multi_query(variants, top_k)
        else:
            return self.vector_store.search_hybrid(query, top_k)

    # ── Re-Ranking & Context Compression ──────────────────────────────────

    def rerank(self, query: str,
               results: List[Tuple[Dict, float]]) -> List[Tuple[Dict, float]]:
        if not results:
            return results
        pairs = [[query, item[0]["text"]] for item in results]
        try:
            scores = self.reranker.predict(pairs)
        except Exception:
            return results
        reranked = [(results[i][0], float(scores[i])) for i in range(len(results))]
        return sorted(reranked, key=lambda x: -x[1])

    def compress_context(self, results: List[Tuple[Dict, float]],
                         query: str) -> List[Tuple[Dict, float]]:
        if len(results) <= 1:
            return results
        unique = [results[0]]
        for doc, score in results[1:]:
            is_dup = False
            for kept, _ in unique:
                # Simple overlap deduplication
                a = set(doc["text"].lower().split())
                b = set(kept["text"].lower().split())
                overlap = len(a & b) / max(len(a | b), 1)
                if overlap > 0.85:
                    is_dup = True
                    break
            if not is_dup:
                unique.append((doc, score))
        return unique

    def filter_context(self, results: List[Tuple[Dict, float]],
                       min_score: float = 0.0) -> List[Tuple[Dict, float]]:
        return [(doc, score) for doc, score in results if score >= min_score]

    # ── Generation ────────────────────────────────────────────────────────

    def build_prompt(self, query: str, context_chunks: List[Dict],
                     conversation_context: str = "") -> str:
        ctx_str = "\n---\n".join(
            f"[Source: {c.get('metadata', {}).get('source', 'unknown')}]\n{c['text']}"
            for c in context_chunks
        )
        conv_section = f"\nConversation history:\n{conversation_context}\n" if conversation_context else ""
        return (f"You are a precise AI assistant. Answer the question using ONLY the context below.\n"
                f"If the context does not contain the answer, say 'I don't have enough information.'\n\n"
                f"Context:\n{ctx_str}\n"
                f"{conv_section}"
                f"\nQuestion: {query}\nAnswer:")

    def call_ollama(self, prompt: str, model: str) -> str:
        try:
            url = "http://localhost:11434/api/generate"
            payload = {"model": model, "prompt": prompt, "stream": False}
            resp = requests.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            return resp.json().get("response", "No response from Ollama.")
        except Exception as e:
            return f"[Ollama error: {e}]"

    def call_openai(self, prompt: str, model: str) -> str:
        try:
            import openai
            client = openai.OpenAI(api_key=config.models.openai_api_key)
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
                temperature=0.2,
            )
            return resp.choices[0].message.content
        except Exception as e:
            return f"[OpenAI error: {e}]"

    def route_generation(self, prompt: str, provider: str, model_name: str) -> str:
        if provider == "openai":
            return self.call_openai(prompt, model_name)
        return self.call_ollama(prompt, model_name)

    def generate_citations(self, chunks: List[Dict]) -> List[Dict]:
        seen = set()
        citations = []
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            source = meta.get("source", "unknown")
            if source not in seen:
                seen.add(source)
                citations.append({
                    "source": source,
                    "page": meta.get("page", ""),
                    "type": meta.get("type", "document"),
                })
        return citations

    # ── Main Pipeline ──────────────────────────────────────────────────────

    def execute_pipeline(self, query: str, provider: str = "ollama",
                         model_name: str = "llama3", strategy: str = "hybrid",
                         conversation_context: str = "") -> Dict[str, Any]:
        # Query understanding
        refined_query = self.rewrite_query(query, conversation_context)
        query_info = self.classify_query(refined_query)

        # Retrieval
        results = self.retrieve(refined_query, strategy)
        if not results:
            return {
                "answer": "No relevant documents found. Please add documents first.",
                "sources": [], "citations": [], "confidence": 0.0,
                "intent": query_info["intent"], "query_type": query_info,
                "retrieved_count": 0, "strategy_used": strategy, "reranked_scores": [],
            }

        # Reranking + compression
        reranked = self.rerank(refined_query, results)
        compressed = self.compress_context(reranked, refined_query)
        top_context = compressed[:config.rag.rerank_top_k]

        # Generation
        context_docs = [item[0] for item in top_context]
        prompt = self.build_prompt(refined_query, context_docs, conversation_context)
        answer = self.route_generation(prompt, provider, model_name)

        # Confidence: sigmoid of top reranker score
        top_score = top_context[0][1] if top_context else 0.0
        confidence = float(torch.sigmoid(torch.tensor(top_score)).item())

        return {
            "answer": answer,
            "sources": context_docs,
            "citations": self.generate_citations(context_docs),
            "confidence": round(confidence, 4),
            "intent": query_info["intent"],
            "query_type": query_info,
            "retrieved_count": len(results),
            "strategy_used": strategy,
            "reranked_scores": [round(s, 4) for _, s in top_context],
        }
