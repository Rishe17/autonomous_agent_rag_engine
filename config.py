import os
from pydantic import BaseModel, Field

class Settings(BaseModel):
    # LLM / Serving Configuration (vLLM / Ollama / OpenAI-compatible endpoint)
    llm_base_url: str = Field(default=os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"))
    llm_api_key: str = Field(default=os.getenv("LLM_API_KEY", "EMPTY"))
    llm_model_name: str = Field(default=os.getenv("LLM_MODEL_NAME", "meta-llama/Meta-Llama-3.1-8B-Instruct"))
    llm_temperature: float = Field(default=0.1)
    llm_max_tokens: int = Field(default=1024)

    # Qdrant Vector DB Configuration
    qdrant_url: str = Field(default=os.getenv("QDRANT_URL", ":memory:"))  # In-memory by default for zero-friction setup
    qdrant_collection_name: str = Field(default="enterprise_knowledge_base")
    embedding_model_name: str = Field(default="all-MiniLM-L6-v2")
    embedding_dim: int = Field(default=384)

    # Agent System Parameters
    max_reflection_retries: int = Field(default=3)
    similarity_top_k: int = Field(default=5)
    rerank_top_k: int = Field(default=3)

settings = Settings()
