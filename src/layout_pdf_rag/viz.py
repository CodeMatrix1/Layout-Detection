"""Optional bbox overlay visualizations."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .models import BBox, LayoutBlock, OCRLine, PageImage


def _color_for_block_type(block_type: str) -> tuple[int, int, int]:
    colors = {
        "heading": (0, 165, 255),
        "paragraph": (0, 200, 0),
        "other": (200, 200, 200),
    }
    return colors.get(block_type, (255, 0, 0))


def draw_boxes(
    image: np.ndarray,
    boxes: list[tuple[BBox, str, str]],
    thickness: int = 2,
) -> np.ndarray:
    out = image.copy()
    for bbox, label, kind in boxes:
        color = _color_for_block_type(kind)
        pt1 = (int(bbox.x0), int(bbox.y0))
        pt2 = (int(bbox.x1), int(bbox.y1))
        cv2.rectangle(out, pt1, pt2, color, thickness)
        if label:
            cv2.putText(
                out,
                label[:40],
                (pt1[0], max(15, pt1[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    return out


def save_page_overlays(
    pages: list[PageImage],
    lines: list[OCRLine],
    blocks: list[LayoutBlock],
    output_dir: Path,
    doc_id: str,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for page in pages:
        page_lines = [ln for ln in lines if ln.page_index == page.page_index]
        page_blocks = [b for b in blocks if b.page_index == page.page_index]
        boxes: list[tuple[BBox, str, str]] = []
        for ln in page_lines:
            boxes.append((ln.bbox, "", "other"))
        for blk in page_blocks:
            boxes.append((blk.bbox, blk.block_type.value, blk.block_type.value))

        overlay = draw_boxes(page.image, boxes)
        out_path = output_dir / f"{doc_id}_page{page.page_index:03d}.png"
        cv2.imwrite(str(out_path), overlay)
        saved.append(out_path)

    return saved
