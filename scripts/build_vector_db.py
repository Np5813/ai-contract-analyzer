"""Build the local vector DB used by the RAG pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.vector_store import build_vector_db  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local vector DB from Kaggle clauses.")
    parser.add_argument("--force", action="store_true", help="Rebuild even if an index already exists.")
    args = parser.parse_args()

    stats = build_vector_db(force=args.force)
    print("Vector DB ready")
    print(f"records: {stats['record_count']}")
    print(f"dimensions: {stats['vector_dimensions']}")
    print(f"index: {stats['index_file']}")


if __name__ == "__main__":
    main()
