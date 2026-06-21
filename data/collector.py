import os
import json
import requests
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from bs4 import BeautifulSoup
import pypdf
import docx


class DataCollector:
    """Loads data from CSV, Excel, PDF, DOCX, TXT, JSON, URLs, and REST APIs."""

    def load_csv(self, path: str, text_column: str = None) -> List[Dict[str, Any]]:
        df = pd.read_csv(path)
        return self._df_to_docs(df, path, text_column)

    def load_excel(self, path: str, text_column: str = None) -> List[Dict[str, Any]]:
        df = pd.read_excel(path)
        return self._df_to_docs(df, path, text_column)

    def _df_to_docs(self, df: pd.DataFrame, source: str, text_column: str = None) -> List[Dict[str, Any]]:
        docs = []
        for i, row in df.iterrows():
            if text_column and text_column in df.columns:
                text = str(row[text_column]) if pd.notna(row[text_column]) else ""
            else:
                text = " | ".join(str(v) for v in row.values if pd.notna(v))
            if text.strip():
                docs.append({"text": text, "metadata": {"source": source, "row": i}})
        return docs

    def load_pdf(self, path: str) -> List[Dict[str, Any]]:
        docs = []
        try:
            with open(path, "rb") as f:
                reader = pypdf.PdfReader(f)
                for i, page in enumerate(reader.pages):
                    text = page.extract_text()
                    if text and text.strip():
                        docs.append({"text": text.strip(), "metadata": {"source": path, "page": i + 1}})
        except Exception as e:
            docs.append({"text": f"PDF read error: {e}", "metadata": {"source": path, "error": True}})
        return docs

    def load_docx(self, path: str) -> List[Dict[str, Any]]:
        docs = []
        try:
            document = docx.Document(path)
            paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
            for i, para in enumerate(paragraphs):
                docs.append({"text": para, "metadata": {"source": path, "paragraph": i}})
        except Exception as e:
            docs.append({"text": f"DOCX read error: {e}", "metadata": {"source": path, "error": True}})
        return docs

    def load_txt(self, path: str, chunk_size: int = 1000) -> List[Dict[str, Any]]:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            chunks = [content[i:i + chunk_size] for i in range(0, len(content), chunk_size)]
            return [{"text": c, "metadata": {"source": path, "chunk": idx}}
                    for idx, c in enumerate(chunks) if c.strip()]
        except Exception as e:
            return [{"text": f"TXT read error: {e}", "metadata": {"source": path, "error": True}}]

    def load_json(self, path: str, text_key: str = "text") -> List[Dict[str, Any]]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return [{"text": str(item.get(text_key, item) if isinstance(item, dict) else item),
                         "metadata": {"source": path, "index": i}} for i, item in enumerate(data)]
            return [{"text": str(data.get(text_key, str(data))), "metadata": {"source": path}}]
        except Exception as e:
            return [{"text": f"JSON read error: {e}", "metadata": {"source": path, "error": True}}]

    def load_url(self, url: str, max_chars: int = 8000) -> List[Dict[str, Any]]:
        try:
            resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            text = soup.get_text(separator=" ", strip=True)
            text = " ".join(text.split())[:max_chars]
            return [{"text": text, "metadata": {"source": url, "type": "web"}}]
        except Exception as e:
            return [{"text": f"URL fetch error: {e}", "metadata": {"source": url, "error": True}}]

    def load_api(self, url: str, params: Dict = None, headers: Dict = None,
                 text_key: str = "text") -> List[Dict[str, Any]]:
        try:
            resp = requests.get(url, params=params or {}, headers=headers or {}, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return [{"text": str(item.get(text_key, str(item)) if isinstance(item, dict) else item),
                         "metadata": {"source": url, "index": i}} for i, item in enumerate(data)]
            return [{"text": str(data.get(text_key, str(data))), "metadata": {"source": url}}]
        except Exception as e:
            return [{"text": f"API error: {e}", "metadata": {"source": url, "error": True}}]

    def load_file(self, path: str, **kwargs) -> List[Dict[str, Any]]:
        ext = Path(path).suffix.lower()
        loaders = {
            ".csv": self.load_csv,
            ".xlsx": self.load_excel,
            ".xls": self.load_excel,
            ".pdf": self.load_pdf,
            ".docx": self.load_docx,
            ".txt": self.load_txt,
            ".json": self.load_json,
        }
        loader = loaders.get(ext)
        if not loader:
            raise ValueError(f"Unsupported file type: {ext}")
        return loader(path, **kwargs)

    def load_directory(self, dir_path: str, extensions: List[str] = None,
                       **kwargs) -> List[Dict[str, Any]]:
        extensions = extensions or [".txt", ".pdf", ".docx", ".csv", ".json"]
        all_docs = []
        for p in Path(dir_path).rglob("*"):
            if p.suffix.lower() in extensions:
                try:
                    all_docs.extend(self.load_file(str(p), **kwargs))
                except Exception:
                    pass
        return all_docs
