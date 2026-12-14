"""
LLM client configuration for the Talent Market Scout Agent.
Handles model selection, fallbacks, and structured output.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import get_settings


def get_chat_model(temperature: float = 0.0) -> BaseChatModel:
    """
    Return a working Gemini chat model with automatic fallback.
    Tries multiple model names in order until one works.
    """
    settings = get_settings()
    
    # Model fallback chain (latest to most stable)
    models_to_try = [
        "gemini-2.0-flash-exp",  # Experimental but available
        "gemini-1.5-flash",      # Stable, widely available
        "gemini-1.5-flash-001",  # Specific version fallback
    ]
    
    last_error = None
    
    for model_name in models_to_try:
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                temperature=temperature,
                google_api_key=settings.google_api_key,
                convert_system_message_to_human=True,
            )
            # Test the model immediately
            test_response = llm.invoke("Say 'ok'")
            if test_response and test_response.content:
                print(f"[LLM] Using model: {model_name}")
                return llm
        except Exception as e:
            last_error = e
            print(f"[LLM] {model_name} failed: {str(e)[:100]}")
            continue
    
    # If we get here, all models failed
    raise RuntimeError(
        f"No working Gemini model found. Last error: {last_error}. "
        "Check your GOOGLE_API_KEY and model access at https://aistudio.google.com/"
    )


def get_structured_llm(schema: Any, temperature: float = 0.0) -> Any:
    """
    Return a model configured for structured output with the given schema.
    """
    llm = get_chat_model(temperature=temperature)
    return llm.with_structured_output(schema)


def get_tool_calling_llm(temperature: float = 0.0) -> BaseChatModel:
    """
    Return a model configured for tool calling.
    """
    return get_chat_model(temperature=temperature)