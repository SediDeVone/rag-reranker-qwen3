from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Centralized application configuration loaded from environment variables.

    - TORCH_RERANKER_MODEL_ID: HF model id for the cross-encoder reranker
    - TORCH_DEVICE: Torch device string (e.g., "cpu", "cuda")
    - RERANK_API_KEY: Optional API key for protecting /rerank endpoint
    """
    TORCH_RERANKER_MODEL_ID: str = os.getenv("TORCH_RERANKER_MODEL_ID", "Qwen/Qwen3-Reranker-4B")
    TORCH_DEVICE: str = os.getenv("TORCH_DEVICE", "cuda")
    RERANK_API_KEY: str = os.getenv("RERANK_API_KEY", "")


# Singleton settings instance to be imported across the app
settings = Settings()
