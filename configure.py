import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

BASE_DIR = Path(__file__).resolve().parent

@dataclass
class ModelConfig:
    classical_models: List[str] = field(default_factory=lambda: ["logistic_regression", "xgboost", "random_forest"])
    embedding_model_name: str = "BAAI/bge-large-en-v1.5"
    reranker_model_name: str = "BAAI/bge-reranker-large"
    llm_provider: str = "ollama"  # or 'openai'
    llm_model: str = "llama3"

@dataclass
class RAGConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    similarity_top_k: int = 10
    rerank_top_k: int = 3
    rrf_k: int = 60

@dataclass
class PathsConfig:
    data_dir: Path = BASE_DIR / "data"
    vector_store_dir: Path = BASE_DIR / "vector_db"
    model_dir: Path = BASE_DIR / "models"
    logs_dir: Path = BASE_DIR / "logs"

class EnterpriseConfig:
    models = ModelConfig()
    rag = RAGConfig()
    paths = PathsConfig()
    
    def __init__(self):
        for path in vars(self.paths).values():
            if isinstance(path, Path):
                path.mkdir(parents=True, exist_ok=True)

config = EnterpriseConfig()