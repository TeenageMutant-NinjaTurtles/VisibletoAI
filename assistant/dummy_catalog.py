"""Dummy makeup mini-shop generator and local HTTP server.

Publisher side (temporary replacement until the real mini-shop exists).
The assistant must NEVER import or read the raw JSON catalog directly — it
only accesses the generated HTML pages over HTTP (e.g. http://127.0.0.1:8001).
"""

from __future__ import annotations

import functools
import html
import json
import pathlib
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import httpx

BASE_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_PRODUCTS_FILE = BASE_DIR / "dummy_products.json"
DEFAULT_SITE_DIR = BASE_DIR / "dummy_shop"


def load_products(products_file: pathlib.Path = DEFAULT_PRODUCTS_FILE) -> List[Dict[str, Any]]:
    """Load the 30 dummy makeup products from JSON."""
    with products_file.open("r", encoding="utf-8") as f:
        return json.load(f)


def product_to_jsonld(product: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a product record into schema.org Product JSON-LD."""
    additional_properties = [
        {"@type": "PropertyValue", "name": "shade", "value": product["shade"]},
        {"@type": "PropertyValue", "name": "undertone", "value": product["undertone"]},
        {"@type": "PropertyValue", "name": "skinTypes", "value": product["skin_types"]},
        {"@type": "PropertyValue", "name": "finish", "value": product["finish"]},
        {"@type": "PropertyValue", "name": "coverage", "value": product["coverage"]},
        {"@type": "PropertyValue", "name": "keyIngredients", "value": product["key_ingredients"]},
        {"@type": "PropertyValue", "name": "concerns", "value": product["concerns"]},
        {"@type": "PropertyValue", "name": "vegan", "value": product["vegan"]},
        {"@type": "PropertyValue", "name": "crueltyFree", "value": product["cruelty_free"]},
        {"@type": "PropertyValue", "name": "fragranceFree", "value": product["fragrance_free"]},
        {"@type": "PropertyValue", "name": "waterproof", "value": product["waterproof"]},
        {"@type": "PropertyValue", "name": "spf", "value": product["spf"]},
        {"@type": "PropertyValue", "name": "volume", "value": product["volume"]},
    ]

    return {
        "@context": "https://schema.org",
        "@type": "Product",
        "sku": product["id"],
        "name": product["name"],
        "brand": {"@type": "Brand", "name": product["brand"]},
        "category": product["category"],
        "description": product["description"],
        "offers": {
            "@type": "Offer",
            "priceCurrency": "EUR",
            "price": round(float(product["price_eur"]), 2),
            "availability": (
                "https://schema.org/InStock"
                if product.get("in_stock", True)
                else "https://schema.org/OutOfStock"
            ),
        },
        "aggregateRating": {
            "@type": "AggregateRating",
            "ratingValue": product["rating"],
            "reviewCount": product["review_count"],
        },
        "additionalProperty": additional_properties,
    }


def render_product_page(product: Dict[str, Any]) -> str:
    """Render a single product HTML page.

    Deliberately keeps visible HTML concise while placing detailed attributes
    (skin type, finish, coverage, SPF, vegan, etc.) inside JSON-LD so that
    toggling `use_structured_data` in the assistant cleanly demonstrates how
    structured data affects retrieval and recommendations.
    """
    ld_json = json.dumps(product_to_jsonld(product), ensure_ascii=False)
    name = html.escape(product["name"])
    brand = html.escape(product["brand"])
    category = html.escape(product["category"])
    description = html.escape(product["description"])
    price = f"{float(product['price_eur']):.2f} EUR"

    return (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        f"<title>{name} - {brand}</title>"
        f'<script type="application/ld+json">{ld_json}</script>'
        "</head>"
        "<body>"
        f"<h1>{name}</h1>"
        f'<p class="brand">{brand}</p>'
        f'<p class="category">{category}</p>'
        f'<p class="description">{description}</p>'
        f'<p class="price">{price}</p>'
        "</body>"
        "</html>"
    )


def build_dummy_site(
    products_file: pathlib.Path = DEFAULT_PRODUCTS_FILE,
    site_dir: pathlib.Path = DEFAULT_SITE_DIR,
) -> List[Dict[str, Any]]:
    """Generate static HTML product pages and index.html for the dummy shop."""
    products = load_products(products_file)
    site_dir.mkdir(parents=True, exist_ok=True)

    # Clear old generated product HTML files to keep the catalog clean.
    for old_file in site_dir.glob("*.html"):
        old_file.unlink()

    links = []
    for product in products:
        filename = f"{product['id'].lower()}.html"
        (site_dir / filename).write_text(render_product_page(product), encoding="utf-8")
        links.append(
            f'<li><a href="{filename}">{html.escape(product["name"])} '
            f'({html.escape(product["brand"])} - {html.escape(product["category"])})</a></li>'
        )

    index_html = (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        "<title>Dummy Makeup Mini-Shop</title>"
        "</head>"
        "<body>"
        "<h1>Makeup Product Catalog</h1>"
        f"<p>{len(products)} products available.</p>"
        f"<ul>{''.join(links)}</ul>"
        "</body>"
        "</html>"
    )
    (site_dir / "index.html").write_text(index_html, encoding="utf-8")
    return products


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep notebook/CLI output clean.


class CatalogServer:
    """In-process threaded HTTP server serving the generated dummy shop."""

    def __init__(
        self,
        site_dir: pathlib.Path = DEFAULT_SITE_DIR,
        host: str = "127.0.0.1",
        port: int = 8001,
    ) -> None:
        self.site_dir = pathlib.Path(site_dir)
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}"
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "CatalogServer":
        if self._server is not None:
            return self
        handler = functools.partial(_QuietHandler, directory=str(self.site_dir))
        self._server = ThreadingHTTPServer((self.host, self.port), handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

        for _ in range(30):
            try:
                httpx.get(f"{self.url}/index.html", timeout=1.0)
                return self
            except httpx.TransportError:
                time.sleep(0.1)
        raise RuntimeError(f"Dummy catalog server failed to start at {self.url}")

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "CatalogServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def main() -> None:
    products = build_dummy_site()
    print(f"Generated {len(products)} makeup product pages in {DEFAULT_SITE_DIR}")
    with CatalogServer() as server:
        print(f"Serving dummy makeup catalog at {server.url} (press Ctrl+C to stop)")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping dummy catalog server.")


if __name__ == "__main__":
    main()
