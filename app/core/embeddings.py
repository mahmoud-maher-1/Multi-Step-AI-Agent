"""
Embedding model factory — returns a cached embedding model for vector operations.

Uses sentence-transformers for local, free, offline-capable embeddings.
The model is downloaded once and cached automatically by HuggingFace.
"""

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached embedding model instance.

    Uses all-MiniLM-L6-v2 by default (~80MB, fast, good quality).
    Automatically uses GPU (CUDA) if available, otherwise CPU.
    Configurable via EMBEDDING_MODEL in .env.
    """
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
