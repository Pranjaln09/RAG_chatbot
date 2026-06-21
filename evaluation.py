import numpy as np
from typing import List

class RAGEvaluationFramework:
    @staticmethod
    def calculate_reciprocal_rank(retrieved_ids: List[Any], ground_truth_id: Any) -> float:
        if ground_truth_id in retrieved_ids:
            return 1.0 / (retrieved_ids.index(ground_truth_id) + 1)
        return 0.0

    @staticmethod
    def compute_context_relevance(retrieved_chunks: List[str], target_keywords: List[str]) -> float:
        """Evaluates structural precision density matches."""
        if not retrieved_chunks:
            return 0.0
        scores = []
        for chunk in retrieved_chunks:
            matches = sum(1 for word in target_keywords if word.lower() in chunk.lower())
            scores.append(matches / max(len(target_keywords), 1))
        return float(np.mean(scores))

    @staticmethod
    def compute_jaccard_faithfulness(generated_answer: str, retrieved_context: str) -> float:
        a = set(generated_answer.lower().split())
        b = set(retrieved_context.lower().split())
        if not a or not b:
            return 0.0
        return float(len(a.intersection(b)) / len(a.union(b)))