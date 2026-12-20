"""Configuration for the Visible to AI makeup recommendation assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from openai import OpenAI


@dataclass
class AssistantConfig:
    """Central settings for the assistant pipeline.

    Keep these fixed during experiments when measuring the impact of
    publisher-side content changes (e.g., descriptions or JSON-LD).
    """

    provider: str = "ollama"                  # "ollama" or "openai"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = "ollama"                   # Ollama ignores the key value
    model: str = "qwen3.5:9b"                 # Local Ollama chat/recommendation model
    embed_model: str = "nomic-embed-text"     # Local Ollama embedding model
    doc_prefix: str = "search_document: "     # Expected by nomic-embed-text
    query_prefix: str = "search_query: "      # Expected by nomic-embed-text

    catalog_url: str = "http://127.0.0.1:8001"
    use_structured_data: bool = True          # Toggle JSON-LD ingestion
    top_k: int = 5
    temperature: Optional[float] = 0.0        # None uses the model default
    repeat_runs: int = 5
    disable_thinking: bool = True             # Disable Qwen3.5 reasoning tokens when supported
    request_timeout: float = 120.0


def get_config(provider: Optional[str] = None) -> AssistantConfig:
    """Create an AssistantConfig from defaults and optional environment overrides."""
    selected = (provider or os.getenv("ASSISTANT_PROVIDER", "ollama")).lower()

    if selected == "ollama":
        return AssistantConfig(
            provider="ollama",
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
            model=os.getenv("OLLAMA_MODEL", "qwen3.5:9b"),
            embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            doc_prefix="search_document: ",
            query_prefix="search_query: ",
            catalog_url=os.getenv("CATALOG_URL", "http://127.0.0.1:8001"),
            use_structured_data=os.getenv("USE_STRUCTURED_DATA", "true").lower() == "true",
            top_k=int(os.getenv("ASSISTANT_TOP_K", "5")),
            temperature=0.0,
            repeat_runs=int(os.getenv("ASSISTANT_REPEAT_RUNS", "5")),
            disable_thinking=os.getenv("OLLAMA_DISABLE_THINKING", "true").lower() == "true",
        )

    if selected == "openai":
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable is required when provider='openai'.")
        return AssistantConfig(
            provider="openai",
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=api_key,
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            embed_model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            doc_prefix="",
            query_prefix="",
            catalog_url=os.getenv("CATALOG_URL", "http://127.0.0.1:8001"),
            use_structured_data=os.getenv("USE_STRUCTURED_DATA", "true").lower() == "true",
            top_k=int(os.getenv("ASSISTANT_TOP_K", "5")),
            temperature=0.0,
            repeat_runs=int(os.getenv("ASSISTANT_REPEAT_RUNS", "5")),
            disable_thinking=False,
        )

    raise ValueError(f"Unsupported provider '{selected}'. Use 'ollama' or 'openai'.")


def create_client(config: AssistantConfig) -> OpenAI:
    """Create an OpenAI-compatible SDK client for the configured provider."""
    return OpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        timeout=config.request_timeout,
    )
