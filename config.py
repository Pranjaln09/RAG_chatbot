import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

BASE_DIR = Path(__file__).resolve().parent

@dataclass
class ModelConfig:
    classical_models: List[str] = field(default_factory=lambda: ["logistic_regression", "naive_bayes", "random_forest", "xgboost", "svm"])
    embedding_model_name: str = "BAAI/bge-large-en-v1.5"
    reranker_model_name: str = "BAAI/bge-reranker-large"
    llm_provider: str = "ollama"
    llm_model: str = "llama3"
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = "gpt-4o"

@dataclass
class RAGConfig:
    chunk_size: int = 512
    chunk_overlap: int = 64
    similarity_top_k: int = 10
    rerank_top_k: int = 3
    rrf_k: int = 60
    use_hybrid: bool = True
    sparse_weight: float = 0.3
    dense_weight: float = 0.7

@dataclass
class PathsConfig:
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "sample")
    vector_store_dir: Path = field(default_factory=lambda: BASE_DIR / "vector_db" / "store")
    chroma_dir: Path = field(default_factory=lambda: BASE_DIR / "vector_db" / "chroma")
    model_dir: Path = field(default_factory=lambda: BASE_DIR / "models" / "saved")
    logs_dir: Path = field(default_factory=lambda: BASE_DIR / "logs")
    mlflow_dir: Path = field(default_factory=lambda: BASE_DIR / "logs" / "mlruns")

class EnterpriseConfig:
    def __init__(self):
        self.models = ModelConfig()
        self.rag = RAGConfig()
        self.paths = PathsConfig()
        for path in vars(self.paths).values():
            if isinstance(path, Path):
                path.mkdir(parents=True, exist_ok=True)

config = EnterpriseConfig()
