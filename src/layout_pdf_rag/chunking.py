"""Chunking strategies: fixed, sentence, layout-aware."""

from __future__ import annotations

import re
import uuid

from .models import BlockType, Chunk, LayoutBlock


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def chunk_fixed(
    full_text: str,
    chunk_size: int = 400,
    overlap: int = 50,
    doc_id: str = "doc",
) -> list[Chunk]:
    """Fixed-size character windows with overlap."""
    chunks: list[Chunk] = []
    text = full_text.strip()
    if not text:
        return chunks

    start = 0
    idx = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_fixed_{idx}",
                    text=piece,
                    method="fixed",
                    metadata={"start": start, "end": end},
                )
            )
            idx += 1
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_sentence(
    full_text: str,
    max_chars: int = 500,
    doc_id: str = "doc",
) -> list[Chunk]:
    """Group sentences up to max_chars per chunk."""
    sentences = re.split(r"(?<=[.!?])\s+", full_text.strip())
    chunks: list[Chunk] = []
    buffer: list[str] = []
    buf_len = 0
    idx = 0

    def flush_buf() -> None:
        nonlocal buffer, buf_len, idx
        if buffer:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_sentence_{idx}",
                    text=" ".join(buffer),
                    method="sentence",
                )
            )
            idx += 1
            buffer = []
            buf_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if buf_len + len(sent) + 1 > max_chars and buffer:
            flush_buf()
        buffer.append(sent)
        buf_len += len(sent) + 1
    flush_buf()
    return chunks


def chunk_layout_aware(
    blocks: list[LayoutBlock],
    max_chars: int = 600,
    doc_id: str = "doc",
) -> list[Chunk]:
    """Merge layout blocks on the same page when under max_chars; flush at headings."""
    ordered = sorted(blocks, key=lambda b: b.reading_order)
    chunks: list[Chunk] = []
    buffer_blocks: list[LayoutBlock] = []
    buf_len = 0
    idx = 0

    def flush_blocks() -> None:
        nonlocal buffer_blocks, buf_len, idx
        if not buffer_blocks:
            return
        text = "\n\n".join(b.text for b in buffer_blocks)
        bbox = buffer_blocks[0].bbox
        for b in buffer_blocks[1:]:
            bbox = bbox.union(b.bbox)
        dominant = max(
            buffer_blocks,
            key=lambda b: len(b.text),
        ).block_type
        chunks.append(
            Chunk(
                chunk_id=f"{doc_id}_layout_{idx}",
                text=text,
                method="layout_aware",
                page_index=buffer_blocks[0].page_index,
                bbox=bbox,
                block_type=dominant,
                metadata={
                    "block_count": len(buffer_blocks),
                    "reading_orders": [b.reading_order for b in buffer_blocks],
                },
            )
        )
        idx += 1
        buffer_blocks = []
        buf_len = 0

    for block in ordered:
        block_len = len(block.text)
        is_heading = block.block_type == BlockType.HEADING

        if is_heading and buffer_blocks:
            flush_blocks()

        if block_len > max_chars:
            if buffer_blocks:
                flush_blocks()
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}_layout_{idx}",
                    text=block.text[:max_chars],
                    method="layout_aware",
                    page_index=block.page_index,
                    bbox=block.bbox,
                    block_type=block.block_type,
                    metadata={"truncated": True, "reading_order": block.reading_order},
                )
            )
            idx += 1
            continue

        if buf_len + block_len + 2 > max_chars and buffer_blocks:
            flush_blocks()

        buffer_blocks.append(block)
        buf_len += block_len + 2

        if is_heading:
            flush_blocks()

    flush_blocks()
    return chunks


def build_all_chunks(
    full_text: str,
    blocks: list[LayoutBlock],
    doc_id: str,
    cfg: dict,
) -> dict[str, list[Chunk]]:
    c = cfg.get("chunking", {})
    return {
        "fixed": chunk_fixed(
            full_text,
            chunk_size=c.get("fixed_size", 400),
            overlap=c.get("fixed_overlap", 50),
            doc_id=doc_id,
        ),
        "sentence": chunk_sentence(
            full_text,
            max_chars=c.get("sentence_max_chars", 500),
            doc_id=doc_id,
        ),
        "layout_aware": chunk_layout_aware(
            blocks,
            max_chars=c.get("layout_max_chars", 600),
            doc_id=doc_id,
        ),
    }
