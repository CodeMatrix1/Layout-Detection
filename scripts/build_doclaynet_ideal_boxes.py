#!/usr/bin/env python3
"""Render DocLayNet ground-truth boxes onto images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from layout_pdf_rag.doclaynet.constants import (
    DOCLAYNET_CATEGORIES,
    DOCLAYNET_CATEGORY_COLORS,
)
from layout_pdf_rag.doclaynet.dataset import load_yolo_val_split


def draw_label(image, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    y = max(16, y)
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.rectangle(image, (x, y - th - 7), (x + tw + 6, y), color, -1)
    cv2.putText(
        image,
        text,
        (x + 3, y - 4),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def render_ideal_boxes(
    data_dir: Path,
    output_dir: Path,
    split: str,
    max_samples: int | None,
) -> int:
    import cv2

    samples = load_yolo_val_split(data_dir, split=split, max_samples=max_samples)
    if not samples:
        raise RuntimeError(f"No samples loaded from {data_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        image = cv2.imread(str(sample.image_path))
        if image is None:
            continue

        for ann in sample.annotations:
            cat_id = int(ann["category_id"])
            label = DOCLAYNET_CATEGORIES[cat_id - 1]
            color = DOCLAYNET_CATEGORY_COLORS[label]
            x, y, w, h = ann["bbox"]
            x0, y0, x1, y1 = map(round, [x, y, x + w, y + h])
            cv2.rectangle(image, (x0, y0), (x1, y1), color, 2)
            draw_label(image, label, x0, y0, color)

        out_path = output_dir / f"{sample.image_path.stem}_ideal_boxes.png"
        cv2.imwrite(str(out_path), image)

    return len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ideal DocLayNet bbox images")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "doclaynet")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "doclaynet" / "ideal_boxes",
    )
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Limit images to render (use 0 for all)",
    )
    args = parser.parse_args()

    max_samples = args.max_samples if args.max_samples > 0 else None
    count = render_ideal_boxes(args.data_dir, args.output, args.split, max_samples)
    print(f"Wrote {count} ideal boxed image(s) to {args.output}")


if __name__ == "__main__":
    main()
