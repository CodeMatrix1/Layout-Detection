"""Load DocLayNet validation data (YOLO or COCO format)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..models import BBox
from .constants import DOCLAYNET_CATEGORIES, DOCLAYNET_CATEGORY_IDS


@dataclass
class DocLayNetSample:
    image_id: str
    image_path: Path
    width: int
    height: int
    annotations: list[dict]  # COCO-style: category_id, bbox [x,y,w,h]


def _yolo_line_to_bbox(
    parts: list[str], img_w: int, img_h: int
) -> tuple[int, list[float]] | None:
    if len(parts) < 5:
        return None
    cls_id = int(parts[0])
    cx, cy, w, h = map(float, parts[1:5])
    x0 = (cx - w / 2) * img_w
    y0 = (cy - h / 2) * img_h
    return cls_id, [x0, y0, w * img_w, h * img_h]


def load_yolo_val_split(
    data_root: Path,
    split: str = "val",
    max_samples: int | None = None,
) -> list[DocLayNetSample]:
    """
    Load DocLayNet in YOLO layout (juliozhao/doclayout-yolo-DocLayNet).
    Expected: data_root/images/{split}/, data_root/labels/{split}/, {split}.txt
    """
    data_root = Path(data_root)
    split_file = data_root / f"{split}.txt"
    if not split_file.exists():
        split_file = data_root / "val.txt"

    if not split_file.exists():
        raise FileNotFoundError(
            f"Split file not found under {data_root}. "
            "Run: python scripts/download_doclaynet.py"
        )

    image_paths: list[Path] = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        if not p.is_absolute():
            p = data_root / p
        if not p.exists():
            # Try images/{split}/basename
            p = data_root / "images" / split / Path(line).name
        if p.exists():
            image_paths.append(p)

    if max_samples:
        image_paths = image_paths[:max_samples]

    samples: list[DocLayNetSample] = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        label_path = _image_to_label_path(img_path, data_root, split)
        annotations: list[dict] = []
        if label_path.exists():
            for raw in label_path.read_text(encoding="utf-8").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                parsed = _yolo_line_to_bbox(raw.split(), w, h)
                if parsed is None:
                    continue
                cls_id, bbox_xywh = parsed
                # YOLO cls is 0-indexed; DocLayNet COCO ids are 1-indexed
                cat_id = cls_id + 1
                if cat_id < 1 or cat_id > len(DOCLAYNET_CATEGORIES):
                    continue
                annotations.append(
                    {
                        "category_id": cat_id,
                        "category_name": DOCLAYNET_CATEGORIES[cat_id - 1],
                        "bbox": bbox_xywh,
                    }
                )

        samples.append(
            DocLayNetSample(
                image_id=img_path.stem,
                image_path=img_path,
                width=w,
                height=h,
                annotations=annotations,
            )
        )
    return samples


def _image_to_label_path(img_path: Path, data_root: Path, split: str) -> Path:
    name = img_path.name.replace(".png", ".txt").replace(".jpg", ".txt")
    candidates = [
        img_path.parent.parent.parent / "labels" / split / name,
        data_root / "labels" / split / name,
        img_path.with_suffix(".txt"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return data_root / "labels" / split / name


def build_coco_gt_from_samples(samples: list[DocLayNetSample]) -> dict:
    """Build COCO-format ground truth JSON in memory."""
    images = []
    annotations = []
    ann_id = 1
    for img_idx, sample in enumerate(samples):
        image_id = img_idx + 1
        images.append(
            {
                "id": image_id,
                "file_name": sample.image_path.name,
                "width": sample.width,
                "height": sample.height,
            }
        )
        for ann in sample.annotations:
            x, y, w, h = ann["bbox"]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": ann["category_id"],
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    categories = [
        {"id": i + 1, "name": name} for i, name in enumerate(DOCLAYNET_CATEGORIES)
    ]
    return {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def load_coco_val_from_hf_cache(
    cache_dir: Path,
    split: str = "val",
    max_samples: int | None = 100,
) -> list[DocLayNetSample]:
    """Load from HuggingFace datasets cache if available (docling-project/DocLayNet)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("pip install datasets huggingface_hub") from exc

    ds = load_dataset(
        "docling-project/DocLayNet",
        split=split,
        cache_dir=str(cache_dir),
    )
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    samples: list[DocLayNetSample] = []
    out_img = cache_dir / "doclaynet_hf_images" / split
    out_img.mkdir(parents=True, exist_ok=True)

    for row in ds:
        image_id = str(row.get("image_id", row.get("id", len(samples))))
        img = row.get("image")
        if img is None:
            continue
        arr = np.array(img.convert("RGB"))
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        h, w = arr.shape[:2]
        img_path = out_img / f"{image_id}.png"
        if not img_path.exists():
            cv2.imwrite(str(img_path), arr)

        anns = []
        for ann in row.get("annotations", []) or []:
            cat = ann.get("category_id") or ann.get("label")
            bbox = ann.get("bbox")
            if bbox is None:
                continue
            if isinstance(cat, str):
                cat_id = DOCLAYNET_CATEGORY_IDS.get(cat, 0)
            else:
                cat_id = int(cat)
            if cat_id < 1:
                continue
            anns.append({"category_id": cat_id, "bbox": list(bbox)})

        samples.append(
            DocLayNetSample(
                image_id=image_id,
                image_path=img_path,
                width=w,
                height=h,
                annotations=anns,
            )
        )
    return samples
