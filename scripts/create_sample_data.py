#!/usr/bin/env python3
"""Create sample PDFs and benchmark queries for local MVP testing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "pdfs"
QUERIES_PATH = ROOT / "data" / "benchmark" / "queries.json"


def create_sample_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    y = 72
    page.insert_text((72, y), title, fontsize=18)
    y += 36
    for heading, body in sections:
        page.insert_text((72, y), heading, fontsize=14)
        y += 22
        rect = fitz.Rect(72, y, 520, y + 120)
        page.insert_textbox(rect, body, fontsize=11)
        y += 130
    doc.save(path)
    doc.close()


def main() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    QUERIES_PATH.parent.mkdir(parents=True, exist_ok=True)

    doc1 = PDF_DIR / "sample_report.pdf"
    create_sample_pdf(
        doc1,
        "Annual Research Summary",
        [
            (
                "Introduction",
                "This document summarizes findings on document layout analysis. "
                "Layout-aware chunking preserves headings and paragraph boundaries.",
            ),
            (
                "Methods",
                "We use PaddleOCR for text extraction and heuristics for block grouping. "
                "Retrieval uses sentence-transformers with a FAISS index.",
            ),
            (
                "Results",
                "Layout-aware chunks improve semantic retrieval over fixed windows "
                "when queries target section titles and localized content.",
            ),
        ],
    )

    doc2 = PDF_DIR / "sample_memo.pdf"
    create_sample_pdf(
        doc2,
        "Engineering Memo",
        [
            (
                "Overview",
                "The MVP pipeline renders PDFs, runs OCR, and builds structured blocks.",
            ),
            (
                "Benchmarking",
                "Top-1 and Top-3 accuracy compare fixed, sentence, and layout chunking.",
            ),
        ],
    )

    queries = {
        "queries": [
            {
                "query_id": "q1",
                "query": "How does layout-aware chunking compare to fixed windows?",
                "doc_id": "sample_report",
                "relevant_text_substrings": ["Layout-aware chunks", "fixed windows"],
            },
            {
                "query_id": "q2",
                "query": "What OCR engine is used?",
                "doc_id": "sample_report",
                "relevant_text_substrings": ["PaddleOCR"],
            },
            {
                "query_id": "q3",
                "query": "What retrieval metrics are measured?",
                "doc_id": "sample_memo",
                "relevant_text_substrings": ["Top-1", "Top-3"],
            },
            {
                "query_id": "q4",
                "query": "What are the pipeline stages?",
                "doc_id": "sample_memo",
                "relevant_text_substrings": ["renders PDFs", "OCR"],
            },
        ]
    }
    QUERIES_PATH.write_text(json.dumps(queries, indent=2), encoding="utf-8")
    print(f"Created {doc1.name}, {doc2.name}")
    print(f"Wrote {QUERIES_PATH}")


if __name__ == "__main__":
    main()
