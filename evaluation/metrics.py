import math
import numpy as np
from typing import List, Dict, Any, Optional
from sklearn.metrics.pairwise import cosine_similarity


class RAGEvaluationFramework:
    """Comprehensive evaluation: retrieval metrics, generation metrics, and RAG-specific metrics."""

    # ── Retrieval Metrics ────────────────────────────────────────────────

    @staticmethod
    def recall_at_k(retrieved_ids: List, relevant_ids: List, k: int) -> float:
        if not relevant_ids:
            return 0.0
        retrieved_k = set(retrieved_ids[:k])
        relevant = set(relevant_ids)
        return len(retrieved_k & relevant) / len(relevant)

    @staticmethod
    def precision_at_k(retrieved_ids: List, relevant_ids: List, k: int) -> float:
        if not retrieved_ids or k == 0:
            return 0.0
        retrieved_k = retrieved_ids[:k]
        relevant = set(relevant_ids)
        return sum(1 for r in retrieved_k if r in relevant) / k

    @staticmethod
    def mean_reciprocal_rank(all_retrieved: List[List], all_relevant: List) -> float:
        rrs = []
        for retrieved, relevant in zip(all_retrieved, all_relevant):
            relevant_set = {relevant} if not isinstance(relevant, (list, set)) else set(relevant)
            rr = 0.0
            for rank, doc_id in enumerate(retrieved, 1):
                if doc_id in relevant_set:
                    rr = 1.0 / rank
                    break
            rrs.append(rr)
        return float(np.mean(rrs)) if rrs else 0.0

    @staticmethod
    def ndcg_at_k(retrieved_ids: List, relevant_ids: List, k: int) -> float:
        relevant = set(relevant_ids)
        dcg = sum(
            1.0 / math.log2(rank + 2)
            for rank, doc_id in enumerate(retrieved_ids[:k])
            if doc_id in relevant
        )
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
        return float(dcg / max(idcg, 1e-10))

    @staticmethod
    def average_precision(retrieved_ids: List, relevant_ids: List) -> float:
        relevant = set(relevant_ids)
        if not relevant:
            return 0.0
        hits, total = 0, 0.0
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant:
                hits += 1
                total += hits / rank
        return float(total / len(relevant))

    @staticmethod
    def mean_average_precision(all_retrieved: List[List], all_relevant: List[List]) -> float:
        aps = [RAGEvaluationFramework.average_precision(r, rel)
               for r, rel in zip(all_retrieved, all_relevant)]
        return float(np.mean(aps)) if aps else 0.0

    # ── Generation Metrics ────────────────────────────────────────────────

    @staticmethod
    def bleu_score(generated: str, reference: str) -> float:
        def ngrams(tokens: List[str], n: int) -> Dict:
            counts: Dict = {}
            for i in range(len(tokens) - n + 1):
                g = tuple(tokens[i:i + n])
                counts[g] = counts.get(g, 0) + 1
            return counts

        gen_tokens = generated.lower().split()
        ref_tokens = reference.lower().split()
        if not gen_tokens or not ref_tokens:
            return 0.0

        # Brevity penalty
        bp = min(1.0, math.exp(1 - len(ref_tokens) / max(len(gen_tokens), 1)))
        scores = []
        for n in (1, 2):
            gen_ng = ngrams(gen_tokens, n)
            ref_ng = ngrams(ref_tokens, n)
            clip = sum(min(c, ref_ng.get(g, 0)) for g, c in gen_ng.items())
            total = max(sum(gen_ng.values()), 1)
            scores.append(clip / total)

        geom_mean = math.exp(sum(math.log(max(s, 1e-10)) for s in scores) / len(scores))
        return round(float(bp * geom_mean), 4)

    @staticmethod
    def rouge_l(generated: str, reference: str) -> float:
        def lcs_length(a: List, b: List) -> int:
            m, n = len(a), len(b)
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
            return dp[m][n]

        gen_tokens = generated.lower().split()
        ref_tokens = reference.lower().split()
        if not gen_tokens or not ref_tokens:
            return 0.0
        lcs = lcs_length(gen_tokens, ref_tokens)
        precision = lcs / max(len(gen_tokens), 1)
        recall = lcs / max(len(ref_tokens), 1)
        if precision + recall == 0:
            return 0.0
        f1 = 2 * precision * recall / (precision + recall)
        return round(float(f1), 4)

    @staticmethod
    def compute_bertscore(generated: str, reference: str,
                          model=None) -> float:
        if model is not None:
            try:
                gen_emb = model.encode([generated], convert_to_numpy=True)
                ref_emb = model.encode([reference], convert_to_numpy=True)
                sim = cosine_similarity(gen_emb, ref_emb)[0][0]
                return round(float(sim), 4)
            except Exception:
                pass
        # Fallback: token overlap
        a = set(generated.lower().split())
        b = set(reference.lower().split())
        if not a or not b:
            return 0.0
        return round(len(a & b) / max(len(a | b), 1), 4)

    @staticmethod
    def exact_match(generated: str, reference: str) -> float:
        norm = lambda s: " ".join(s.lower().split())
        return 1.0 if norm(generated) == norm(reference) else 0.0

    # ── RAG-Specific Metrics ──────────────────────────────────────────────

    @staticmethod
    def context_relevance(query: str, retrieved_chunks: List[str],
                          model=None) -> float:
        if not retrieved_chunks:
            return 0.0
        if model is not None:
            try:
                q_emb = model.encode([query], convert_to_numpy=True)
                c_embs = model.encode(retrieved_chunks, convert_to_numpy=True)
                sims = cosine_similarity(q_emb, c_embs)[0]
                return round(float(sims.mean()), 4)
            except Exception:
                pass
        # Fallback: keyword overlap
        query_words = set(query.lower().split())
        scores = []
        for chunk in retrieved_chunks:
            chunk_words = set(chunk.lower().split())
            overlap = len(query_words & chunk_words) / max(len(query_words), 1)
            scores.append(overlap)
        return round(float(np.mean(scores)), 4)

    @staticmethod
    def answer_relevance(answer: str, query: str, model=None) -> float:
        if model is not None:
            try:
                a_emb = model.encode([answer], convert_to_numpy=True)
                q_emb = model.encode([query], convert_to_numpy=True)
                return round(float(cosine_similarity(a_emb, q_emb)[0][0]), 4)
            except Exception:
                pass
        a_words = set(answer.lower().split())
        q_words = set(query.lower().split())
        return round(len(a_words & q_words) / max(len(q_words), 1), 4)

    @staticmethod
    def faithfulness(answer: str, context: str) -> float:
        a_words = set(answer.lower().split())
        c_words = set(context.lower().split())
        if not a_words:
            return 0.0
        return round(len(a_words & c_words) / len(a_words), 4)

    @staticmethod
    def context_recall(retrieved_chunks: List[str], ground_truth_answer: str) -> float:
        gt_words = set(ground_truth_answer.lower().split())
        if not gt_words:
            return 0.0
        ctx_words = set(" ".join(retrieved_chunks).lower().split())
        return round(len(gt_words & ctx_words) / len(gt_words), 4)

    # ── Composite Evaluation ──────────────────────────────────────────────

    @staticmethod
    def evaluate_rag_response(query: str, answer: str, retrieved_chunks: List[str],
                              reference_answer: str = None,
                              model=None) -> Dict[str, Any]:
        context = " ".join(retrieved_chunks)
        result: Dict[str, Any] = {
            "context_relevance": RAGEvaluationFramework.context_relevance(query, retrieved_chunks, model),
            "answer_relevance": RAGEvaluationFramework.answer_relevance(answer, query, model),
            "faithfulness": RAGEvaluationFramework.faithfulness(answer, context),
        }
        if reference_answer:
            result["bleu"] = RAGEvaluationFramework.bleu_score(answer, reference_answer)
            result["rouge_l"] = RAGEvaluationFramework.rouge_l(answer, reference_answer)
            result["bertscore"] = RAGEvaluationFramework.compute_bertscore(answer, reference_answer, model)
            result["exact_match"] = RAGEvaluationFramework.exact_match(answer, reference_answer)
            result["context_recall"] = RAGEvaluationFramework.context_recall(retrieved_chunks, reference_answer)
        return result

    @staticmethod
    def evaluate_retrieval(all_retrieved: List[List], all_relevant: List[List],
                           k_values: List[int] = None) -> Dict[str, Any]:
        k_values = k_values or [1, 3, 5, 10]
        results: Dict[str, Any] = {}
        for k in k_values:
            recalls = [RAGEvaluationFramework.recall_at_k(r, rel, k)
                       for r, rel in zip(all_retrieved, all_relevant)]
            precs = [RAGEvaluationFramework.precision_at_k(r, rel, k)
                     for r, rel in zip(all_retrieved, all_relevant)]
            ndcgs = [RAGEvaluationFramework.ndcg_at_k(r, rel, k)
                     for r, rel in zip(all_retrieved, all_relevant)]
            results[f"recall@{k}"] = round(float(np.mean(recalls)), 4)
            results[f"precision@{k}"] = round(float(np.mean(precs)), 4)
            results[f"ndcg@{k}"] = round(float(np.mean(ndcgs)), 4)
        results["mrr"] = RAGEvaluationFramework.mean_reciprocal_rank(all_retrieved, all_relevant)
        results["map"] = RAGEvaluationFramework.mean_average_precision(all_retrieved, all_relevant)
        return results
