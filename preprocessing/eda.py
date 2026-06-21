import numpy as np
import pandas as pd
from collections import Counter
from typing import List, Dict, Any
from sklearn.feature_extraction.text import CountVectorizer


class EDA:
    """Exploratory Data Analysis for document collections."""

    def analyze_dataset(self, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [str(d.get("text", "")) for d in docs]
        lengths = [len(t) for t in texts]
        word_counts = [len(t.split()) for t in texts]
        all_words = " ".join(texts).lower().split()
        return {
            "total_docs": len(docs),
            "avg_char_length": round(np.mean(lengths), 2) if lengths else 0,
            "min_char_length": min(lengths) if lengths else 0,
            "max_char_length": max(lengths) if lengths else 0,
            "std_char_length": round(np.std(lengths), 2) if lengths else 0,
            "avg_word_count": round(np.mean(word_counts), 2) if word_counts else 0,
            "total_words": len(all_words),
            "unique_words": len(set(all_words)),
            "vocab_richness": round(len(set(all_words)) / max(len(all_words), 1), 4),
        }

    def word_frequency(self, docs: List[Dict[str, Any]], top_n: int = 50) -> Dict[str, int]:
        all_words = []
        for doc in docs:
            words = str(doc.get("text", "")).lower().split()
            all_words.extend(w for w in words if w.isalpha() and len(w) > 2)
        return dict(Counter(all_words).most_common(top_n))

    def ngram_frequency(self, docs: List[Dict[str, Any]], n: int = 2,
                        top_k: int = 30) -> List[tuple]:
        texts = [str(d.get("text", "")) for d in docs if d.get("text")]
        if not texts:
            return []
        try:
            vec = CountVectorizer(ngram_range=(n, n), max_features=top_k * 5, stop_words="english")
            X = vec.fit_transform(texts)
            freq = X.sum(axis=0).A1
            vocab = vec.get_feature_names_out()
            pairs = sorted(zip(vocab, freq), key=lambda x: -x[1])
            return pairs[:top_k]
        except Exception:
            return []

    def missing_value_analysis(self, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        missing_text = sum(1 for d in docs if not str(d.get("text", "")).strip())
        missing_meta = sum(1 for d in docs if not d.get("metadata"))
        missing_source = sum(1 for d in docs if not d.get("metadata", {}).get("source"))
        return {
            "total": len(docs),
            "missing_text": missing_text,
            "missing_text_pct": round(missing_text / max(len(docs), 1) * 100, 2),
            "missing_metadata": missing_meta,
            "missing_source": missing_source,
        }

    def source_distribution(self, docs: List[Dict[str, Any]]) -> Dict[str, int]:
        sources = [d.get("metadata", {}).get("source", "unknown") for d in docs]
        return dict(Counter(sources))

    def length_distribution(self, docs: List[Dict[str, Any]]) -> Dict[str, float]:
        lengths = [len(str(d.get("text", ""))) for d in docs]
        if not lengths:
            return {}
        return {
            "p25": float(np.percentile(lengths, 25)),
            "p50": float(np.percentile(lengths, 50)),
            "p75": float(np.percentile(lengths, 75)),
            "p90": float(np.percentile(lengths, 90)),
            "p95": float(np.percentile(lengths, 95)),
            "mean": float(np.mean(lengths)),
            "std": float(np.std(lengths)),
        }

    def to_dataframe(self, docs: List[Dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for doc in docs:
            row = {"text": doc.get("text", "")}
            meta = doc.get("metadata", {})
            for k, v in meta.items():
                row[f"meta_{k}"] = v
            rows.append(row)
        return pd.DataFrame(rows)
