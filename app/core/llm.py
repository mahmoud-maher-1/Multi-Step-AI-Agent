"""
LLM factory — returns the configured chat model (Ollama, OpenAI, or Groq).

The LLM instance is cached per provider+model combination to avoid
creating a new client object on every call.

Usage:
    from app.core.llm import get_llm
    llm = get_llm()
"""

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from app.core.config import settings


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    """Return a cached LangChain chat model based on the configured provider."""
    provider = settings.LLM_PROVIDER.lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY must be set in .env when LLM_PROVIDER=openai"
            )
        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
        )

    elif provider == "groq":
        from langchain_groq import ChatGroq

        if not settings.GROQ_API_KEY:
            raise ValueError(
                "GROQ_API_KEY must be set in .env when LLM_PROVIDER=groq"
            )
        return ChatGroq(
            model=settings.GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. Use 'ollama', 'openai', or 'groq'."
        )
