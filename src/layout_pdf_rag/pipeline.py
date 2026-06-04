"""End-to-end PDF processing pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .chunking import build_all_chunks
from .config import load_config
from .embedding import Embedder
from .layout import infer_layout_blocks
from .layout_detector import LayoutDetector
from .layout_refinement import refine_detected_regions
from .layout_yolo import infer_layout_blocks_from_detector
from .models import Chunk, LayoutBlock, OCRLine
from .ocr import OCRExtractor
from .pdf_render import render_pdf
from .retrieval import ChunkIndex


def _build_layout_blocks(
    lines: list[OCRLine],
    pages: list,
    cfg: dict[str, Any],
) -> tuple[list[LayoutBlock], str]:
    """Choose the configured layout backend and return structured blocks."""
    layout_cfg = cfg.get("layout", {})
    backend = layout_cfg.get("backend", "heuristic")

    if backend == "yolo":
        # Use DocLayout-YOLO regions, then assign OCR lines to detected regions.
        det_cfg = layout_cfg.get("detector", {})
        detector = LayoutDetector(
            model_path=det_cfg.get("model_path"),
            conf_threshold=det_cfg.get("conf_threshold", 0.25),
            imgsz=det_cfg.get("imgsz", 1024),
            device=det_cfg.get("device", "cpu"),
            hf_repo=det_cfg.get("hf_repo"),
            hf_filename=det_cfg.get("hf_filename"),
        )
        regions = detector.detect_document(pages)
        refinement_cfg = {
            **layout_cfg.get("refinement", {}),
            "vlm": {**cfg.get("vlm", {})},
        }
        regions = refine_detected_regions(
            regions,
            pages=pages,
            config=refinement_cfg,
            ocr_lines=lines,
        )
        blocks = infer_layout_blocks_from_detector(
            lines,
            regions,
            min_iou=layout_cfg.get("min_line_region_iou", 0.1),
            min_region_confidence=det_cfg.get("conf_threshold", 0.25),
        )
        return blocks, "yolo"

    # Fallback: infer paragraphs/headings directly from OCR geometry.
    blocks = infer_layout_blocks(
        lines,
        heading_height_ratio=layout_cfg.get("heading_height_ratio", 1.35),
        paragraph_gap_ratio=layout_cfg.get("paragraph_gap_ratio", 1.8),
        column_x_tolerance=layout_cfg.get("column_x_tolerance", 40),
    )
    return blocks, "heuristic"


def process_pdf(
    pdf_path: Path | str,
    config: dict[str, Any] | None = None,
    doc_id: str | None = None,
) -> dict[str, Any]:
    """Run full pipeline: render → OCR → layout → chunk."""
    cfg = config or load_config()
    path = Path(pdf_path)
    doc_id = doc_id or path.stem

    # Render PDF pages to images so OCR and layout detection share coordinates.
    pages = render_pdf(path, dpi=cfg.get("pdf", {}).get("dpi", 150))

    # Extract OCR lines with text, confidence, and line-level bounding boxes.
    ocr_cfg = cfg.get("ocr", {})
    extractor = OCRExtractor(
        lang=ocr_cfg.get("lang", "en"),
        use_angle_cls=ocr_cfg.get("use_angle_cls", True),
        min_confidence=ocr_cfg.get("min_confidence", 0.5),
    )
    lines = extractor.extract_document(pages)

    # Convert OCR lines into higher-level layout blocks.
    blocks, layout_backend = _build_layout_blocks(lines, pages, cfg)

    # Build text chunks using all configured chunking strategies.
    full_text = "\n\n".join(b.text for b in sorted(blocks, key=lambda b: b.reading_order))
    chunk_sets = build_all_chunks(full_text, blocks, doc_id, cfg)

    return {
        "doc_id": doc_id,
        "pdf_path": str(path),
        "page_count": len(pages),
        "line_count": len(lines),
        "block_count": len(blocks),
        "full_text": full_text,
        "lines": lines,
        "blocks": blocks,
        "chunks": chunk_sets,
        "pages": pages,
        "layout_backend": layout_backend,
    }


def build_retrieval_index(
    chunks: list[Chunk],
    config: dict[str, Any] | None = None,
) -> ChunkIndex:
    """Embed chunks and build the vector retrieval index."""
    cfg = config or load_config()
    model_name = cfg.get("embedding", {}).get("model_name", "all-MiniLM-L6-v2")
    index = ChunkIndex(Embedder(model_name=model_name))
    index.build(chunks)
    return index


def serialize_pipeline_result(result: dict[str, Any], output_dir: Path) -> None:
    """Save chunks and metadata to JSON (excluding raw images)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    doc_id = result["doc_id"]

    def chunk_to_dict(c: Chunk) -> dict:
        """Convert a chunk dataclass into JSON-safe fields."""
        d = {
            "chunk_id": c.chunk_id,
            "text": c.text,
            "method": c.method,
            "page_index": c.page_index,
            "metadata": c.metadata,
        }
        if c.bbox:
            d["bbox"] = c.bbox.to_list()
        if c.block_type:
            d["block_type"] = c.block_type.value
        return d

    # Keep serialized output lightweight by excluding raw page images and OCR lines.
    payload = {
        "doc_id": doc_id,
        "pdf_path": result["pdf_path"],
        "page_count": result["page_count"],
        "line_count": result["line_count"],
        "block_count": result["block_count"],
        "chunks": {
            method: [chunk_to_dict(c) for c in chunks]
            for method, chunks in result["chunks"].items()
        },
    }
    out_path = output_dir / f"{doc_id}_pipeline.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
