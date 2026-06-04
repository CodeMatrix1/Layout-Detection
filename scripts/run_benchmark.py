#!/usr/bin/env python3
"""Run retrieval + layout benchmark across chunking methods."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from layout_pdf_rag.benchmark import run_full_benchmark
from layout_pdf_rag.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark chunking + retrieval")
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=ROOT / "data" / "pdfs",
        help="Directory containing PDFs",
    )
    parser.add_argument(
        "--queries",
        type=Path,
        default=ROOT / "data" / "benchmark" / "queries.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports",
    )
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    if not list(args.pdf_dir.glob("*.pdf")):
        print(f"No PDFs in {args.pdf_dir}. Run: python scripts/create_sample_data.py")
        sys.exit(1)

    cfg = load_config(args.config)
    print("Running benchmark ...")
    results = run_full_benchmark(args.pdf_dir, args.queries, args.output, cfg)

    print("\nRetrieval comparison:")
    print(results["retrieval"].to_string(index=False))
    print("\nLayout metrics:")
    print(results["layout"].to_string(index=False))
    print(f"\nWrote CSVs to {args.output}")


if __name__ == "__main__":
    main()
