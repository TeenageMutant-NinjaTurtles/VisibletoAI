"""CLI entry point for the local makeup recommendation assistant."""

from __future__ import annotations

import argparse
import contextlib
import pathlib
import sys
from typing import Iterator

if __package__ in (None, ""):
    # Allow running directly as `python assistant/run_assistant.py`.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from assistant.assistant import MakeupAssistant
from assistant.config import get_config
from assistant.dummy_catalog import CatalogServer, build_dummy_site


@contextlib.contextmanager
def _maybe_dummy_server(catalog_url: str | None) -> Iterator[str]:
    if catalog_url:
        yield catalog_url
        return
    build_dummy_site()
    with CatalogServer() as server:
        print(f"Dummy makeup catalog serving at {server.url}")
        yield server.url


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Visible to AI makeup recommendation assistant.")
    parser.add_argument("--catalog-url", default=None, help="URL of a real mini-shop (uses dummy shop if omitted).")
    parser.add_argument("--model", default=None, help="Override chat model (default: qwen3.5:9b).")
    parser.add_argument("--embed-model", default=None, help="Override embedding model (default: nomic-embed-text).")
    parser.add_argument("--no-structured-data", action="store_true", help="Ignore JSON-LD structured data.")
    parser.add_argument("--k", type=int, default=5, help="Number of top-k candidates retrieved.")
    parser.add_argument("--query", default=None, help="Run a single recommendation query.")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat --query N times and print summary table.")
    parser.add_argument("--interactive", action="store_true", help="Start an interactive Q&A prompt loop.")
    args = parser.parse_args()

    config = get_config()
    if args.model:
        config.model = args.model
    if args.embed_model:
        config.embed_model = args.embed_model
    config.top_k = args.k
    config.use_structured_data = not args.no_structured_data

    with _maybe_dummy_server(args.catalog_url) as url:
        config.catalog_url = url
        assistant = MakeupAssistant(config=config)
        print(
            f"Ingesting {url} (structured_data={config.use_structured_data}, "
            f"model={config.model}, embed_model={config.embed_model})..."
        )
        index = assistant.ingest()
        print(f"Indexed {len(index)} products with {index.dimensions}-dim embeddings.\n")

        if args.query:
            if args.repeats > 1:
                results, table = assistant.evaluate_repeatability(args.query, runs=args.repeats, k=args.k)
                errors = sum(1 for r in results if r["error"])
                print(f"Query: {args.query}")
                print(f"Runs: {args.repeats}, Errors: {errors}\n")
                print(table.to_string())
            else:
                print(assistant.format_result(assistant.ask(args.query, k=args.k)))
            return 0

        if args.interactive:
            print("Enter a makeup request (type 'exit' or 'quit' to stop):")
            while True:
                try:
                    user_query = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not user_query or user_query.lower() in {"exit", "quit"}:
                    break
                print(assistant.format_result(assistant.ask(user_query, k=args.k)))
            return 0

        demo_queries = [
            "I have oily acne-prone skin and need a long-wearing matte foundation that controls shine.",
            "Which fragrance-free, vegan product helps cover redness on sensitive skin?",
            "I need waterproof black mascara that won't smudge at the gym or in the rain.",
        ]
        for query in demo_queries:
            print(assistant.format_result(assistant.ask(query, k=args.k)))
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
