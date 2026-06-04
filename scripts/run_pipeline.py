#!/usr/bin/env python3
"""Process one or more PDFs through the layout-aware pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from layout_pdf_rag.config import load_config
from layout_pdf_rag.pipeline import process_pdf, serialize_pipeline_result
from layout_pdf_rag.viz import save_page_overlays


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PDF layout + chunking pipeline")
    parser.add_argument("pdf", type=Path, nargs="+", help="PDF file(s) to process")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--viz", action="store_true", help="Save bbox overlay PNGs")
    args = parser.parse_args()

    cfg = load_config(args.config)
    for pdf_path in args.pdf:
        print(f"Processing {pdf_path} ...")
        result = process_pdf(pdf_path, cfg)
        serialize_pipeline_result(result, args.output)
        print(
            f"  pages={result['page_count']} lines={result['line_count']} "
            f"blocks={result['block_count']}"
        )
        for method, chunks in result["chunks"].items():
            print(f"  chunks[{method}]={len(chunks)}")

        if args.viz:
            viz_dir = args.output / "visualizations"
            paths = save_page_overlays(
                result["pages"],
                result["lines"],
                result["blocks"],
                viz_dir,
                result["doc_id"],
            )
            print(f"  saved {len(paths)} overlay(s) to {viz_dir}")


if __name__ == "__main__":
    main()
