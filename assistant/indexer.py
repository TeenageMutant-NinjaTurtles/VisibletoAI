"""Step 1 of the assistant pipeline: crawl product website and build vector index."""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import httpx
import numpy as np
from bs4 import BeautifulSoup
from openai import OpenAI


@dataclass
class SearchIndex:
    """In-memory vector search index built exclusively from crawled web pages."""

    ids: List[str]
    names: Dict[str, str]
    documents: Dict[str, str]
    urls: Dict[str, str]
    vectors: np.ndarray
    structured_data: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @property
    def dimensions(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.size else 0

    def __len__(self) -> int:
        return len(self.ids)


def embed_texts(client: OpenAI, texts: List[str], embed_model: str) -> np.ndarray:
    """Embed a batch of texts and L2-normalize them so dot product == cosine similarity."""
    if not texts:
        return np.empty((0, 0), dtype=float)
    response = client.embeddings.create(model=embed_model, input=texts)
    vectors = np.array([item.embedding for item in response.data], dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def _parse_jsonld(soup: BeautifulSoup) -> Dict[str, Any]:
    """Extract the Product JSON-LD object if present."""
    for tag in soup.find_all("script", type="application/ld+json"):
        raw = tag.string or tag.get_text()
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data.get("@type") == "Product":
            return data
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict) and entry.get("@type") == "Product":
                    return entry
        # Fallback: return the first valid JSON-LD object.
        if isinstance(data, dict):
            return data
    return {}


def fetch_product_page(url: str, http_client: Optional[httpx.Client] = None) -> Dict[str, Any]:
    """Fetch a product HTML page and extract visible content plus optional JSON-LD."""
    if http_client is not None:
        html_text = http_client.get(url, timeout=10.0).text
    else:
        html_text = httpx.get(url, timeout=10.0).text

    soup = BeautifulSoup(html_text, "html.parser")
    name_tag = soup.find("h1")
    brand_tag = soup.find("p", class_="brand")
    category_tag = soup.find("p", class_="category")
    desc_tag = soup.find("p", class_="description")
    price_tag = soup.find("p", class_="price")

    return {
        "url": url,
        "name": name_tag.get_text(strip=True) if name_tag else "",
        "brand": brand_tag.get_text(strip=True) if brand_tag else "",
        "category": category_tag.get_text(strip=True) if category_tag else "",
        "description": desc_tag.get_text(strip=True) if desc_tag else "",
        "price": price_tag.get_text(strip=True) if price_tag else "",
        "ld": _parse_jsonld(soup),
    }


def _format_property_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def build_document(page: Dict[str, Any], use_structured_data: bool = True) -> str:
    """Build the text representation of a product page for embedding and LLM prompting.

    When `use_structured_data` is False, JSON-LD metadata is ignored — simulating
    an assistant that only reads visible page copy.
    """
    parts: List[str] = []
    if page.get("name"):
        parts.append(page["name"])
    if page.get("brand") or page.get("category"):
        meta = " - ".join(x for x in (page.get("brand"), page.get("category")) if x)
        parts.append(meta)
    if page.get("description"):
        parts.append(page["description"])
    if page.get("price"):
        parts.append(f"Price: {page['price']}")

    ld = page.get("ld") or {}
    if use_structured_data and ld:
        structured_bits: List[str] = []

        offers = ld.get("offers")
        if isinstance(offers, dict):
            availability = str(offers.get("availability", ""))
            if availability:
                stock_label = "In stock" if availability.endswith("InStock") else "Out of stock"
                structured_bits.append(f"Availability: {stock_label}")

        rating = ld.get("aggregateRating")
        if isinstance(rating, dict) and rating.get("ratingValue") is not None:
            review_count = rating.get("reviewCount")
            if review_count is not None:
                structured_bits.append(f"Rating: {rating['ratingValue']}/5 ({review_count} reviews)")
            else:
                structured_bits.append(f"Rating: {rating['ratingValue']}/5")

        label_map = {
            "shade": "Shade",
            "undertone": "Undertone",
            "skinTypes": "Skin types",
            "finish": "Finish",
            "coverage": "Coverage",
            "keyIngredients": "Key ingredients",
            "concerns": "Concerns",
            "vegan": "Vegan",
            "crueltyFree": "Cruelty-free",
            "fragranceFree": "Fragrance-free",
            "waterproof": "Waterproof",
            "spf": "SPF",
            "volume": "Volume",
        }
        for prop in ld.get("additionalProperty", []):
            if not isinstance(prop, dict):
                continue
            name = prop.get("name")
            value = prop.get("value")
            if not name or value is None or value == "" or value == "n/a":
                continue
            if name == "spf" and value == 0:
                continue
            label = label_map.get(name, name)
            structured_bits.append(f"{label}: {_format_property_value(value)}")

        if structured_bits:
            parts.append("; ".join(structured_bits))

    return ". ".join(part.rstrip(".") for part in parts if part)


def _derive_product_id(page: Dict[str, Any], href: str, use_structured_data: bool) -> str:
    if use_structured_data and page.get("ld", {}).get("sku"):
        return str(page["ld"]["sku"]).upper()
    stem = pathlib.PurePosixPath(urlparse(href).path).stem
    return stem.upper()


def ingest_catalog(
    client: OpenAI,
    catalog_url: str,
    embed_model: str,
    doc_prefix: str = "search_document: ",
    use_structured_data: bool = True,
) -> SearchIndex:
    """Crawl catalog_url/index.html, follow product links, and build the SearchIndex."""
    index_url = urljoin(catalog_url.rstrip("/") + "/", "index.html")
    base_netloc = urlparse(index_url).netloc

    ids: List[str] = []
    names: Dict[str, str] = {}
    documents: Dict[str, str] = {}
    urls: Dict[str, str] = {}
    structured_data: Dict[str, Dict[str, Any]] = {}
    seen_urls = set()

    with httpx.Client(timeout=10.0) as http_client:
        start_html = http_client.get(index_url).text
        soup = BeautifulSoup(start_html, "html.parser")

        for anchor in soup.select("a[href]"):
            href = anchor["href"].strip()
            if not href or href.startswith("#") or href.startswith("mailto:"):
                continue
            page_url = urljoin(index_url, href)
            if urlparse(page_url).netloc != base_netloc:
                continue
            if page_url == index_url or page_url in seen_urls:
                continue
            seen_urls.add(page_url)

            page = fetch_product_page(page_url, http_client=http_client)
            product_id = _derive_product_id(page, href, use_structured_data)
            ids.append(product_id)
            names[product_id] = page["name"] or product_id
            documents[product_id] = build_document(page, use_structured_data=use_structured_data)
            urls[product_id] = page_url
            structured_data[product_id] = page["ld"] if use_structured_data else {}

    vectors = embed_texts(
        client=client,
        texts=[doc_prefix + documents[pid] for pid in ids],
        embed_model=embed_model,
    )
    return SearchIndex(
        ids=ids,
        names=names,
        documents=documents,
        urls=urls,
        vectors=vectors,
        structured_data=structured_data,
    )
