"""Steps 2 & 3 of the assistant pipeline: semantic retrieval and LLM recommendation."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from openai import OpenAI

from .config import AssistantConfig, create_client, get_config
from .indexer import SearchIndex, embed_texts, ingest_catalog

PROMPT_TEMPLATE = """You are a neutral makeup shopping assistant. Recommend only makeup products that truly match the user's request, exclusively from the candidate list below. List the best-matching product first and up to two additional products only if they clearly fit. If a recommended product is out of stock, mention that briefly in the reason. If NO candidate product is relevant to the request at all (for example, the user asks for something unrelated to makeup), return an empty JSON array [].
Reply ONLY as valid JSON: [{{"product_id": "...", "reason": "..."}}]

User request: {query}

Candidate products:
{products}"""

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)


def parse_llm_json(text: str) -> Optional[List[Any]]:
    """Parse a JSON array from LLM output, tolerating think tags, code fences, or prose."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "").strip()
    match = re.search(r"\[.*\]", cleaned, re.S)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, list) else None
    except json.JSONDecodeError:
        return None


def search(
    client: OpenAI,
    index: SearchIndex,
    query: str,
    embed_model: str,
    query_prefix: str = "search_query: ",
    k: int = 5,
) -> List[Tuple[str, float]]:
    """Step 2: embed the query and return the top-k most similar (product_id, cosine_score) pairs."""
    if len(index) == 0:
        return []
    k = min(k, len(index))
    query_vec = embed_texts(client, [query_prefix + query], embed_model=embed_model)[0]
    similarities = index.vectors @ query_vec
    top_indices = np.argsort(-similarities)[:k]
    return [(index.ids[i], float(similarities[i])) for i in top_indices]


def recommend(
    client: OpenAI,
    index: SearchIndex,
    query: str,
    candidates: List[str],
    model: str,
    temperature: Optional[float] = 0.0,
    prompt_template: str = PROMPT_TEMPLATE,
    disable_thinking: bool = True,
) -> Tuple[List[str], Dict[str, str], str, str]:
    """Step 3: ask the LLM to recommend products strictly from `candidates`.

    Returns:
        (valid_ids, reasons_by_id, error_message, raw_response_text)
    """
    products_block = "\n".join(f"[{pid}] {index.documents[pid]}" for pid in candidates)
    prompt = prompt_template.format(query=query, products=products_block)

    kwargs: Dict[str, Any] = {}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if disable_thinking:
        # Supported by Ollama's OpenAI-compatible API for Qwen3/Qwen3.5 thinking models.
        kwargs["reasoning_effort"] = "none"

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        **kwargs,
    )
    raw = response.choices[0].message.content or ""
    parsed = parse_llm_json(raw)
    if parsed is None:
        return [], {}, "invalid JSON", raw

    if not parsed:
        return [], {}, "", raw  # Valid empty list (e.g., out-of-domain query)

    recommended_ids: List[str] = []
    reasons: Dict[str, str] = {}
    for entry in parsed:
        if isinstance(entry, dict):
            pid = str(entry.get("product_id", "")).strip().upper()
            reason = str(entry.get("reason", "")).strip()
        else:
            pid = str(entry).strip().upper()
            reason = ""
        if pid:
            recommended_ids.append(pid)
            if reason:
                reasons[pid] = reason

    candidate_set = {c.upper() for c in candidates}
    valid_ids: List[str] = []
    invalid_ids: List[str] = []
    for pid in recommended_ids:
        if pid in candidate_set:
            if pid not in valid_ids:
                valid_ids.append(pid)
        else:
            invalid_ids.append(pid)

    error = f"IDs not in candidate list: {', '.join(invalid_ids)}" if invalid_ids else ""
    valid_reasons = {pid: reasons[pid] for pid in valid_ids if pid in reasons}
    return valid_ids, valid_reasons, error, raw


class MakeupAssistant:
    """High-level wrapper for the 3-step makeup recommendation assistant."""

    def __init__(
        self,
        config: Optional[AssistantConfig] = None,
        client: Optional[OpenAI] = None,
        prompt_template: str = PROMPT_TEMPLATE,
    ) -> None:
        self.config = config or get_config()
        self.client = client or create_client(self.config)
        self.prompt_template = prompt_template
        self.index: Optional[SearchIndex] = None

    def ingest(
        self,
        catalog_url: Optional[str] = None,
        use_structured_data: Optional[bool] = None,
    ) -> SearchIndex:
        """Crawl the catalog website and build (or rebuild) the search index."""
        url = catalog_url or self.config.catalog_url
        use_ld = self.config.use_structured_data if use_structured_data is None else use_structured_data
        self.index = ingest_catalog(
            client=self.client,
            catalog_url=url,
            embed_model=self.config.embed_model,
            doc_prefix=self.config.doc_prefix,
            use_structured_data=use_ld,
        )
        return self.index

    def _require_index(self) -> SearchIndex:
        if self.index is None:
            raise RuntimeError("No search index loaded. Call assistant.ingest() first.")
        return self.index

    def search(self, query: str, k: Optional[int] = None) -> List[Tuple[str, float]]:
        """Retrieve the top-k most similar products for a query."""
        index = self._require_index()
        return search(
            client=self.client,
            index=index,
            query=query,
            embed_model=self.config.embed_model,
            query_prefix=self.config.query_prefix,
            k=k if k is not None else self.config.top_k,
        )

    def recommend(
        self,
        query: str,
        candidates: List[str],
    ) -> Tuple[List[str], Dict[str, str], str, str]:
        """Run the LLM recommendation step over an explicit list of candidate IDs."""
        index = self._require_index()
        return recommend(
            client=self.client,
            index=index,
            query=query,
            candidates=candidates,
            model=self.config.model,
            temperature=self.config.temperature,
            prompt_template=self.prompt_template,
            disable_thinking=self.config.disable_thinking,
        )

    def ask(self, query: str, k: Optional[int] = None) -> Dict[str, Any]:
        """Run retrieval + recommendation end-to-end for a single user query."""
        hits = self.search(query, k=k)
        candidates = [pid for pid, _ in hits]
        recommended, reasons, error, raw = self.recommend(query, candidates)
        return {
            "query": query,
            "top_k": candidates,
            "top_k_scores": hits,
            "recommended": recommended,
            "reasons": reasons,
            "error": error,
            "raw": raw,
        }

    def format_result(self, result: Dict[str, Any]) -> str:
        """Format a single `ask()` result cleanly for console or notebook display."""
        index = self._require_index()
        lines = [
            f"Query:       {result['query']}",
            f"Top-k:       {', '.join(result['top_k']) or '(none)'}",
        ]
        if result["recommended"]:
            rec_summary = ", ".join(f"{pid} ({index.names.get(pid, pid)})" for pid in result["recommended"])
            lines.append(f"Recommended: {rec_summary} | {result['error'] or 'no errors'}")
            for pid in result["recommended"]:
                reason = result["reasons"].get(pid, "")
                if reason:
                    lines.append(f"   - {pid}: {reason}")
        else:
            status = result["error"] or "empty list returned"
            lines.append(f"Recommended: (none) | {status}")
            if result["error"]:
                lines.append(f"Raw output:  {result['raw'][:400]}")
        return "\n".join(lines)

    def evaluate_repeatability(
        self,
        query: str,
        runs: Optional[int] = None,
        k: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
        """Run the same query multiple times and tabulate top-k vs recommended counts."""
        index = self._require_index()
        n_runs = runs if runs is not None else self.config.repeat_runs
        results = [self.ask(query, k=k) for _ in range(n_runs)]

        top_k_counts = pd.Series([pid for r in results for pid in r["top_k"]], dtype="object").value_counts()
        rec_counts = pd.Series([pid for r in results for pid in r["recommended"]], dtype="object").value_counts()
        table = (
            pd.DataFrame({"in_top_k": top_k_counts, "recommended": rec_counts})
            .fillna(0)
            .astype(int)
            .sort_values(["recommended", "in_top_k"], ascending=False)
        )
        table.insert(0, "Product", [index.names.get(pid, pid) for pid in table.index])
        return results, table
