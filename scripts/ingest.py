#!/usr/bin/env python
"""CLI: ingest biomedical papers and build the FAISS index."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import BiomedicalRAGPipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest papers and build FAISS index")
    parser.add_argument(
        "--papers-dir",
        type=Path,
        default=None,
        help="Directory containing PDF/TXT/MD files (default: data/papers)",
    )
    args = parser.parse_args()

    pipeline = BiomedicalRAGPipeline()
    count = pipeline.ingest_and_index(args.papers_dir)
    print(f"Indexed {count} chunks successfully.")


if __name__ == "__main__":
    main()
