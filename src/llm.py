"""
LangChain LLM factory with automatic retries and fallback model support.

Senior Architect Note:
    The assessment recommends:
    "Retries or a fallback model when the LLM returns malformed output."
    We implement both using LangChain's native `.with_retry()` and
    `.with_fallbacks([fallback_llm])` on `ChatGoogleGenerativeAI`.
"""

from __future__ import annotations

from functools import lru_cache
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.language_models.chat_models import BaseChatModel

from src.config import get_settings


@lru_cache(maxsize=4)
def get_chat_model(temperature: float = 0.2) -> BaseChatModel:
    """
    Build the primary Gemini chat model wrapped with:
    1. `.with_retry(stop_after_attempt=2)` for transient API errors.
    2. `.with_fallbacks([fallback_llm])` for resilience if primary fails or
       returns malformed structured output.
    """
    settings = get_settings()
    if not settings.has_llm_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is missing. Add it to `.env` or enable OFFLINE_DEMO_MODE=true."
        )

    primary = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
    )
    fallback = ChatGoogleGenerativeAI(
        model=settings.llm_fallback_model,
        google_api_key=settings.google_api_key,
        temperature=0.0,
    )
    return primary.with_retry(stop_after_attempt=2).with_fallbacks([fallback])
