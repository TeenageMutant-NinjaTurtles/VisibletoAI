"""Visible to AI - Makeup Product Recommendation Assistant."""

from .assistant import MakeupAssistant, PROMPT_TEMPLATE, parse_llm_json, recommend, search
from .config import AssistantConfig, create_client, get_config
from .indexer import SearchIndex, build_document, embed_texts, fetch_product_page, ingest_catalog

__all__ = [
    "AssistantConfig",
    "MakeupAssistant",
    "PROMPT_TEMPLATE",
    "SearchIndex",
    "build_document",
    "create_client",
    "embed_texts",
    "fetch_product_page",
    "get_config",
    "ingest_catalog",
    "parse_llm_json",
    "recommend",
    "search",
]
