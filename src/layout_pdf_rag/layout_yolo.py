"""Build layout blocks from DocLayout-YOLO regions + OCR lines."""

from __future__ import annotations

from .layout import bbox_iou
from .layout_detector import DetectedRegion, doclaynet_class_name
from .models import BlockType, BBox, LayoutBlock, OCRLine


def _region_to_block_type(class_name: str) -> BlockType:
    name = doclaynet_class_name(class_name).lower()
    if name in ("title", "section-header"):
        return BlockType.HEADING
    if name in ("text", "list-item", "caption", "footnote"):
        return BlockType.PARAGRAPH
    return BlockType.OTHER


def assign_lines_to_regions(
    lines: list[OCRLine],
    regions: list[DetectedRegion],
    min_iou: float = 0.1,
) -> tuple[dict[int, list[OCRLine]], list[OCRLine]]:
    """Assign each OCR line to the region with highest IoU (same page)."""
    region_lines: dict[int, list[OCRLine]] = {i: [] for i in range(len(regions))}
    unassigned: list[OCRLine] = []

    for line in lines:
        best_iou = 0.0
        best_idx = -1
        for i, region in enumerate(regions):
            if region.page_index != line.page_index:
                continue
            iou = bbox_iou(line.bbox, region.bbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = i
        if best_idx >= 0 and best_iou >= min_iou:
            region_lines[best_idx].append(line)
        else:
            unassigned.append(line)

    return region_lines, unassigned


def infer_layout_blocks_from_detector(
    lines: list[OCRLine],
    regions: list[DetectedRegion],
    min_iou: float = 0.1,
    min_region_confidence: float = 0.0,
) -> list[LayoutBlock]:
    """
    Convert YOLO regions + OCR lines into LayoutBlocks.
    Text comes from OCR lines inside each region; fallback to empty string.
    """
    filtered = [r for r in regions if r.confidence >= min_region_confidence]
    if not filtered and regions:
        filtered = regions

    # Reading order: page, y, x
    indexed = list(enumerate(filtered))
    indexed.sort(key=lambda t: (t[1].page_index, t[1].bbox.y0, t[1].bbox.x0))

    region_lines, unassigned = assign_lines_to_regions(lines, filtered, min_iou=min_iou)
    blocks: list[LayoutBlock] = []

    for order, (idx, region) in enumerate(indexed):
        reg_lines = sorted(
            region_lines.get(idx, []),
            key=lambda ln: (ln.bbox.y0, ln.bbox.x0),
        )
        text = " ".join(ln.text for ln in reg_lines).strip()
        block_type = _region_to_block_type(region.class_name)
        blocks.append(
            LayoutBlock(
                page_index=region.page_index,
                block_type=block_type,
                text=text,
                bbox=region.bbox,
                reading_order=order,
                line_indices=[id(ln) for ln in reg_lines],
            )
        )

    # Unassigned OCR lines → paragraph blocks (fallback)
    for line in unassigned:
        blocks.append(
            LayoutBlock(
                page_index=line.page_index,
                block_type=BlockType.PARAGRAPH,
                text=line.text,
                bbox=line.bbox,
                reading_order=len(blocks),
                line_indices=[id(line)],
            )
        )

    blocks.sort(key=lambda b: (b.page_index, b.bbox.y0, b.bbox.x0))
    for order, block in enumerate(blocks):
        block.reading_order = order

    return blocks
