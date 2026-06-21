import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple


class DataValidator:
    """Validates, deduplicates, and detects outliers in document collections."""

    def validate_documents(self, docs: List[Dict[str, Any]]) -> Tuple[List[Dict], Dict]:
        report = {"total": len(docs), "valid_count": 0, "removed_count": 0, "issues": {}}
        valid = []
        for i, doc in enumerate(docs):
            issues = self._check_document(doc)
            if issues:
                report["issues"][i] = issues
            else:
                valid.append(doc)
        report["valid_count"] = len(valid)
        report["removed_count"] = len(docs) - len(valid)
        return valid, report

    def _check_document(self, doc: Dict) -> List[str]:
        issues = []
        text = doc.get("text", "")
        if not text or not str(text).strip():
            issues.append("empty_text")
        elif len(str(text).strip()) < 10:
            issues.append("too_short")
        if text and self._is_corrupted(str(text)):
            issues.append("corrupted_encoding")
        return issues

    def _is_corrupted(self, text: str) -> bool:
        if not text:
            return False
        non_printable = sum(1 for c in text if ord(c) > 127 and not c.isprintable())
        return non_printable / max(len(text), 1) > 0.30

    def remove_duplicates(self, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        unique = []
        for doc in docs:
            key = hash(str(doc.get("text", ""))[:200].strip().lower())
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        return unique

    def detect_outliers(self, docs: List[Dict[str, Any]]) -> List[int]:
        if not docs:
            return []
        lengths = [len(str(doc.get("text", ""))) for doc in docs]
        arr = np.array(lengths, dtype=float)
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        return [i for i, length in enumerate(lengths) if length < lower or length > upper]

    def validate_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        return {
            "shape": df.shape,
            "missing_values": df.isnull().sum().to_dict(),
            "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
            "duplicates": int(df.duplicated().sum()),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "memory_usage_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
        }

    def check_missing_values(self, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        missing_text = sum(1 for d in docs if not d.get("text", "").strip())
        missing_metadata = sum(1 for d in docs if not d.get("metadata"))
        missing_source = sum(1 for d in docs if not d.get("metadata", {}).get("source"))
        return {
            "total_docs": len(docs),
            "missing_text": missing_text,
            "missing_metadata": missing_metadata,
            "missing_source": missing_source,
        }
