"""
Centralized configuration for the Talent Market Scout Agent.

Senior Architect Note:
    All environment-driven settings live here in one place so that no module
    reads `os.getenv()` ad-hoc. This makes testing, overriding defaults, and
    explaining configuration in an interview effortless.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load `.env` if present (safe no-op if the user exports env vars directly).
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    # --- LLM Settings ---
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "gemini-2.5-pro").strip()

    # --- Jobs API Settings (Adzuna primary; zero-key public boards fallback) ---
    adzuna_app_id: str = os.getenv("ADZUNA_APP_ID", "").strip()
    adzuna_app_key: str = os.getenv("ADZUNA_APP_KEY", "").strip()
    adzuna_country: str = os.getenv("ADZUNA_COUNTRY", "us").strip().lower()

    # --- Agent Graph Thresholds ---
    # If fewer than `min_postings_threshold` relevant postings are found,
    # the graph routes to `broaden_search` (up to `max_search_retries` = 2).
    min_postings_threshold: int = int(os.getenv("MIN_POSTINGS_THRESHOLD", "15"))
    max_search_retries: int = 2

    # When postings exceed `analysis_batch_size` (and always when > 200),
    # LangGraph's `Send` API fans out parallel `analyse_batch` nodes.
    analysis_batch_size: int = int(os.getenv("ANALYSIS_BATCH_SIZE", "50"))

    # --- Confidence Tag Thresholds (explicit & justifiable per PDF) ---
    # High: >= 20 relevant postings; Medium: 8-19 postings; Low: < 8 postings.
    high_confidence_min_postings: int = 20
    medium_confidence_min_postings: int = 8

    # --- Execution Mode ---
    offline_demo_mode: bool = False
    @property
    def has_llm_key(self) -> bool:
        """True if a real Google Gemini API key is configured."""
        return bool(self.google_api_key) and "your_" not in self.google_api_key

    @property
    def has_adzuna_keys(self) -> bool:
        """True if both Adzuna App ID and App Key are configured."""
        return (
            bool(self.adzuna_app_id)
            and bool(self.adzuna_app_key)
            and "your_" not in self.adzuna_app_id
        )


def get_settings() -> Settings:
    s = Settings()
    if not s.has_llm_key and not s.offline_demo_mode:
        import warnings
        warnings.warn(
            "GOOGLE_API_KEY not set. Agent will use STATIC DEMO DATA. "
            "Add GOOGLE_API_KEY to .env for live results.",
            stacklevel=2,
        )
    return s
