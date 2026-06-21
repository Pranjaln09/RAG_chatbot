"""
Unit tests for the RAG chatbot project.

Run with:
    pytest tests/test_rag.py -v
    pytest tests/test_rag.py -v --cov=. --cov-report=term-missing
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# TestDataValidator
# ─────────────────────────────────────────────────────────────────────────────
class TestDataValidator:
    @pytest.fixture(autouse=True)
    def setup(self):
        from data.validator import DataValidator
        self.v = DataValidator()

    def test_empty_doc_removed(self):
        docs = [{"text": "", "metadata": {}}, {"text": "   ", "metadata": {}},
                {"text": "Valid document text here.", "metadata": {}}]
        valid, report = self.v.validate_documents(docs)
        assert len(valid) == 1
        assert valid[0]["text"] == "Valid document text here."
        assert report["removed_count"] == 2

    def test_valid_doc_passes(self):
        docs = [{"text": "This is a valid document with sufficient content.", "metadata": {"source": "t"}}]
        valid, report = self.v.validate_documents(docs)
        assert len(valid) == 1
        assert report["valid_count"] == 1

    def test_duplicate_removal(self):
        text = "Duplicate document content here for testing."
        docs = [{"text": text, "metadata": {"source": "a"}},
                {"text": text, "metadata": {"source": "b"}},
                {"text": "Completely different content.", "metadata": {"source": "c"}}]
        unique = self.v.remove_duplicates(docs)
        assert len(unique) == 2

    def test_outlier_detection(self):
        docs = [{"text": "x " * 5, "metadata": {}}] * 2 + \
               [{"text": "word " * 1000, "metadata": {}}]
        outliers = self.v.detect_outliers(docs)
        assert isinstance(outliers, list)

    def test_validate_dataframe(self):
        df = pd.DataFrame({"text": ["Good doc.", None, "Another good doc."],
                           "source": ["a", "b", "c"]})
        report = self.v.validate_dataframe(df)
        assert "missing_values" in report
        assert "duplicates" in report
        assert report["shape"] == (3, 2)


# ─────────────────────────────────────────────────────────────────────────────
# TestHybridVectorStore
# ─────────────────────────────────────────────────────────────────────────────
class TestHybridVectorStore:
    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
        from vector_db.vector_engine import HybridVectorStore
        import faiss

        FAKE_DIM = 64

        class _FakeEncoder:
            def encode(self, texts, **kwargs):
                n = len(texts) if isinstance(texts, list) else 1
                return np.random.rand(n, FAKE_DIM).astype("float32")

            def get_sentence_embedding_dimension(self):
                return FAKE_DIM

        self.store = HybridVectorStore.__new__(HybridVectorStore)
        self.store.encoder = _FakeEncoder()
        self.store.dimension = FAKE_DIM
        self.store.index = faiss.IndexFlatIP(FAKE_DIM)
        self.store.documents = []
        from collections import defaultdict
        self.store._inverted_index = defaultdict(dict)
        self.store._doc_lengths = []
        self.store._idf_cache = {}
        self.store._k1 = 1.5
        self.store._b = 0.75
        self.store._chroma_collection = None

    def _docs(self, n=3):
        return [{"text": f"Document {i} covers retrieval augmented generation techniques.",
                 "metadata": {"source": f"src_{i}"}} for i in range(n)]

    def test_add_and_search_dense(self):
        self.store.add_documents(self._docs(3))
        results = self.store.search_dense("retrieval augmented generation", top_k=3)
        assert isinstance(results, list)
        assert len(results) > 0
        assert isinstance(results[0], tuple)

    def test_chunking(self):
        long_text = "word " * 600
        chunks = self.store.recursive_chunk_text(long_text, max_chunk_size=100, overlap=10)
        assert isinstance(chunks, list)
        assert len(chunks) > 1

    def test_hybrid_search_returns_results(self):
        self.store.add_documents(self._docs(5))
        results = self.store.search_hybrid("document generation", top_k=3)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_get_stats(self):
        self.store.add_documents(self._docs(4))
        stats = self.store.get_stats()
        assert "num_chunks" in stats
        assert stats["num_chunks"] > 0

    def test_save_and_load(self, tmp_path):
        self.store.add_documents(self._docs(3))
        save_path = str(tmp_path / "store")
        self.store.save(save_path)
        from vector_db.vector_engine import HybridVectorStore
        import faiss
        from collections import defaultdict
        new_store = HybridVectorStore.__new__(HybridVectorStore)

        class _FakeEncoder:
            def encode(self, texts, **kwargs):
                n = len(texts) if isinstance(texts, list) else 1
                return np.random.rand(n, 64).astype("float32")
            def get_sentence_embedding_dimension(self):
                return 64

        new_store.encoder = _FakeEncoder()
        new_store.dimension = 64
        new_store.index = faiss.IndexFlatIP(64)
        new_store.documents = []
        new_store._inverted_index = defaultdict(dict)
        new_store._doc_lengths = []
        new_store._idf_cache = {}
        new_store._k1 = 1.5
        new_store._b = 0.75
        new_store._chroma_collection = None
        new_store.load(save_path)
        assert len(new_store.documents) == len(self.store.documents)


# ─────────────────────────────────────────────────────────────────────────────
# TestRAGEvaluationFramework
# ─────────────────────────────────────────────────────────────────────────────
class TestRAGEvaluationFramework:
    @pytest.fixture(autouse=True)
    def setup(self):
        from evaluation.metrics import RAGEvaluationFramework
        self.ev = RAGEvaluationFramework()

    def test_recall_at_k(self):
        assert self.ev.recall_at_k(["a", "b", "c"], ["a"], k=3) == pytest.approx(1.0)
        assert self.ev.recall_at_k(["x", "y", "z"], ["a"], k=3) == pytest.approx(0.0)

    def test_precision_at_k(self):
        score = self.ev.precision_at_k(["a", "x", "y"], ["a"], k=3)
        assert score == pytest.approx(1 / 3, rel=1e-3)

    def test_mrr(self):
        score = self.ev.mean_reciprocal_rank([["x", "a", "y"]], [["a"]])
        assert score == pytest.approx(0.5)

    def test_ndcg_at_k(self):
        score = self.ev.ndcg_at_k(["a", "b", "c"], ["a", "c"], k=3)
        assert 0.0 <= score <= 1.0

    def test_bleu_score(self):
        score = self.ev.bleu_score("the cat sat on the mat", "the cat is on the mat")
        assert 0.0 <= score <= 1.0

    def test_rouge_l_identical(self):
        text = "retrieval augmented generation is powerful"
        score = self.ev.rouge_l(text, text)
        assert score == pytest.approx(1.0, rel=1e-2)

    def test_faithfulness(self):
        answer = "FAISS is a library for similarity search."
        context = "FAISS (Facebook AI Similarity Search) is an efficient library for similarity search."
        score = self.ev.faithfulness(answer, context)
        assert 0.0 <= score <= 1.0

    def test_evaluate_rag_response(self):
        result = self.ev.evaluate_rag_response(
            query="What is RAG?",
            answer="RAG is retrieval augmented generation.",
            retrieved_chunks=["RAG combines retrieval with generation.", "LLMs generate text."],
            reference_answer="Retrieval Augmented Generation uses external knowledge."
        )
        assert "faithfulness" in result
        assert "context_relevance" in result
        assert "bleu" in result


# ─────────────────────────────────────────────────────────────────────────────
# TestEphemeralMemoryManager
# ─────────────────────────────────────────────────────────────────────────────
class TestEphemeralMemoryManager:
    @pytest.fixture(autouse=True)
    def setup(self):
        from rag.memory import EphemeralMemoryManager
        self.mem = EphemeralMemoryManager(max_turns=5)

    def test_append_and_retrieve(self):
        self.mem.append_turn("user", "What is RAG?")
        self.mem.append_turn("assistant", "RAG stands for Retrieval Augmented Generation.")
        history = self.mem.get_chat_history()
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"

    def test_max_turns_limit(self):
        for i in range(10):
            self.mem.append_turn("user", f"Query {i}")
            self.mem.append_turn("assistant", f"Answer {i}")
        history = self.mem.get_chat_history()
        assert len(history) <= self.mem.max_turns * 2

    def test_clear_memory(self):
        self.mem.append_turn("user", "test query")
        self.mem.clear_memory()
        assert len(self.mem.get_chat_history()) == 0

    def test_summarize_context(self):
        self.mem.append_turn("user", "Tell me about vector databases.")
        self.mem.append_turn("assistant", "Vector databases store embeddings.")
        summary = self.mem.summarize_context()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_session_stats(self):
        self.mem.append_turn("user", "Query 1")
        stats = self.mem.get_session_stats()
        assert isinstance(stats, dict)
        assert "total_queries" in stats
        assert stats["total_queries"] >= 1
