#!/usr/bin/env python
"""CLI: query the biomedical literature RAG assistant."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import BiomedicalRAGPipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the biomedical RAG assistant")
    parser.add_argument("question", type=str, help="Research question to answer")
    parser.add_argument("--json", action="store_true", help="Output full result as JSON")
    args = parser.parse_args()

    pipeline = BiomedicalRAGPipeline()
    result = pipeline.query(args.question)

    if args.json:
        print(
            json.dumps(
                {
                    "question": result.question,
                    "answer": result.answer,
                    "faithfulness_score": result.validation.faithfulness_score,
                    "verdict": result.validation.verdict,
                    "is_faithful": result.validation.is_faithful,
                    "warnings": result.validation.warnings,
                    "sources": result.sources,
                },
                indent=2,
            )
        )
        return

    print(f"\n{'='*60}\nQuestion: {result.question}\n{'='*60}\n")
    print(result.answer)
    print(f"\n{'─'*60}")
    print(f"Faithfulness: {result.validation.faithfulness_score:.2f} ({result.validation.verdict})")
    if result.validation.warnings:
        for w in result.validation.warnings:
            print(f"  ⚠ {w}")
    print(f"\nSources ({len(result.sources)}):")
    for src in result.sources:
        print(f"  [{src['index']}] {src['filename']} (score={src['score']:.3f})")


if __name__ == "__main__":
    main()
