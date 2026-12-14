"""Build or rebuild the persistent ChromaDB vector index from the TitanCloud runbook PDF."""

from __future__ import annotations

import argparse
import sys

from rag import get_or_build_collection, load_settings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest the TitanCloud SRE runbook PDF into ChromaDB."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete any existing ChromaDB collection and re-embed all chunks.",
    )
    args = parser.parse_args()

    try:
        settings = load_settings()
        collection = get_or_build_collection(settings=settings, rebuild=args.rebuild)
        count = collection.count()
        print(f"Collection '{settings.collection_name}' ready with {count} chunks.")
        return 0
    except Exception as exc:
        print(f"Error during ingestion: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
