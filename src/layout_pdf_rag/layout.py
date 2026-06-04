"""Lightweight layout heuristics: headings, paragraphs, reading order."""

from __future__ import annotations

import numpy as np

from .models import BlockType, BBox, LayoutBlock, OCRLine
from .ocr import median_line_height


def _x_overlap(a: BBox, b: BBox) -> float:
    overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    return max(0.0, overlap) / max(1.0, min(a.width, b.width))


def _vertical_gap(prev: OCRLine, curr: OCRLine) -> float:
    return curr.bbox.y0 - prev.bbox.y1


def infer_layout_blocks(
    lines: list[OCRLine],
    heading_height_ratio: float = 1.35,
    paragraph_gap_ratio: float = 1.8,
    column_x_tolerance: float = 40.0,
) -> list[LayoutBlock]:
    """
    Group OCR lines into layout blocks using geometry heuristics.
    Detect headings via taller line height; group paragraphs by vertical gap.
    """
    if not lines:
        return []

    median_h = median_line_height(lines)
    heading_threshold = median_h * heading_height_ratio
    paragraph_gap_threshold = median_h * paragraph_gap_ratio

    # Reading order: top-to-bottom, left-to-right (page, y, x)
    sorted_lines = sorted(
        lines,
        key=lambda ln: (ln.page_index, ln.bbox.y0, ln.bbox.center_x),
    )

    blocks: list[LayoutBlock] = []
    current_lines: list[OCRLine] = []
    current_type = BlockType.PARAGRAPH

    def flush() -> None:
        nonlocal current_lines, current_type
        if not current_lines:
            return
        text = " ".join(ln.text for ln in current_lines)
        bbox = current_lines[0].bbox
        for ln in current_lines[1:]:
            bbox = bbox.union(ln.bbox)
        blocks.append(
            LayoutBlock(
                page_index=current_lines[0].page_index,
                block_type=current_type,
                text=text,
                bbox=bbox,
                line_indices=[id(ln) for ln in current_lines],
            )
        )
        current_lines = []
        current_type = BlockType.PARAGRAPH

    for i, line in enumerate(sorted_lines):
        is_heading = line.line_height >= heading_threshold or (
            len(line.text) < 80 and line.line_height >= median_h * 1.15
        )

        if not current_lines:
            current_lines = [line]
            current_type = BlockType.HEADING if is_heading else BlockType.PARAGRAPH
            continue

        prev = current_lines[-1]
        same_page = prev.page_index == line.page_index
        gap = _vertical_gap(prev, line) if same_page else paragraph_gap_threshold + 1
        aligned = _x_overlap(prev.bbox, line.bbox) > 0.25 or abs(
            prev.bbox.x0 - line.bbox.x0
        ) <= column_x_tolerance

        new_block = (
            not same_page
            or gap > paragraph_gap_threshold
            or not aligned
            or (is_heading and current_type != BlockType.HEADING)
            or (not is_heading and current_type == BlockType.HEADING)
        )

        if new_block:
            flush()
            current_lines = [line]
            current_type = BlockType.HEADING if is_heading else BlockType.PARAGRAPH
        else:
            current_lines.append(line)

    flush()

    # Assign global reading order across pages
    for order, block in enumerate(blocks):
        block.reading_order = order

    return blocks


def reading_order_score(predicted: list[LayoutBlock], reference: list[LayoutBlock]) -> float:
    """
    Kendall-like agreement: fraction of adjacent pairs in reference
    that appear in the same relative order in predicted (by bbox center).
    """
    if len(reference) < 2:
        return 1.0

    ref_sorted = sorted(reference, key=lambda b: b.reading_order)
    pred_sorted = sorted(predicted, key=lambda b: (b.page_index, b.bbox.y0, b.bbox.x0))

    ref_ranks = {id(b): i for i, b in enumerate(ref_sorted)}
    pred_order = []
    for pb in pred_sorted:
        for rb in ref_sorted:
            if rb.page_index == pb.page_index and _x_overlap(rb.bbox, pb.bbox) > 0.3:
                pred_order.append(ref_ranks[id(rb)])
                break

    if len(pred_order) < 2:
        return 0.0

    concordant = 0
    total = 0
    for i in range(len(pred_order)):
        for j in range(i + 1, len(pred_order)):
            total += 1
            if (pred_order[i] - pred_order[j]) * (i - j) < 0:
                concordant += 1
            elif pred_order[i] < pred_order[j] and i < j:
                concordant += 1
            elif pred_order[i] > pred_order[j] and i > j:
                concordant += 1
    return concordant / max(1, total)


def bbox_iou(a: BBox, b: BBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def mean_block_iou(predicted: list[LayoutBlock], reference: list[LayoutBlock]) -> float:
    """Greedy match predicted blocks to reference by IoU on same page."""
    if not reference:
        return 0.0
    scores: list[float] = []
    used: set[int] = set()
    for ref in reference:
        best_iou = 0.0
        best_j = -1
        for j, pred in enumerate(predicted):
            if j in used or pred.page_index != ref.page_index:
                continue
            iou = bbox_iou(pred.bbox, ref.bbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            used.add(best_j)
        scores.append(best_iou)
    return float(np.mean(scores)) if scores else 0.0
