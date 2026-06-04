"""Materialize a DocLayNet HF subset to local YOLO-style folders."""

from __future__ import annotations

import json
import shutil
import zipfile
from itertools import islice
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

from .constants import DOCLAYNET_CATEGORIES, DOCLAYNET_CATEGORY_IDS

ICDAR_DEV_URL = (
    "https://ds4sd-icdar23-doclaynet-competition.s3.eu-de.cloud-object-storage.appdomain.cloud/"
    "dev-dataset-public.zip"
)
ICDAR_COMP_IMAGES_URL = (
    "https://ds4sd-icdar23-doclaynet-competition.s3.eu-de.cloud-object-storage.appdomain.cloud/"
    "competition-dataset-public.zip"
)
ICDAR_COMP_GT_URL = (
    "https://ds4sd-icdar23-doclaynet-competition.s3.eu-de.cloud-object-storage.appdomain.cloud/"
    "competition_dataset_groundtruth.zip"
)


def _bbox_xywh_to_yolo(
    bbox_xywh: list[float], img_w: int, img_h: int, category_id: int
) -> str:
    x, y, w, h = bbox_xywh
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    nw = w / img_w
    nh = h / img_h
    cls0 = category_id - 1  # COCO 1-indexed -> YOLO 0-indexed
    return f"{cls0} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"


def materialize_hf_subset_to_yolo(
    output_dir: Path,
    split: str = "val",
    max_samples: int = 200,
    cache_dir: Path | None = None,
) -> int:
    """
    Stream DocLayNet-v1.2 from HuggingFace (no full 72-shard download).
    Writes:
      output_dir/images/{split}/*.png
      output_dir/labels/{split}/*.txt
      output_dir/{split}.txt
    """
    from datasets import load_dataset

    output_dir = Path(output_dir)
    cache_dir = cache_dir or (output_dir / "hf_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    img_dir = output_dir / "images" / split
    lbl_dir = output_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    hf_split = "validation" if split == "val" else split
    ds = load_dataset(
        "docling-project/DocLayNet-v1.2",
        split=hf_split,
        streaming=True,
        cache_dir=str(cache_dir),
    )

    split_lines: list[str] = []
    count = 0

    for row in islice(ds, max_samples):
        image_id = str(row.get("image_id", row.get("id", count)))
        pil_img = row["image"]
        arr = np.array(pil_img.convert("RGB"))
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        h, w = arr.shape[:2]

        img_name = f"{image_id}.png"
        img_path = img_dir / img_name
        cv2.imwrite(str(img_path), bgr)
        split_lines.append(str(img_path.relative_to(output_dir)).replace("\\", "/"))

        label_lines: list[str] = []
        bboxes = row.get("bboxes") or []
        cat_ids = row.get("category_id")
        category_ids_are_one_indexed = cat_ids is not None
        if cat_ids is None:
            cat_ids = row.get("categories") or []

        for bbox, cat in zip(bboxes, cat_ids):
            if isinstance(cat, str):
                cat_id = DOCLAYNET_CATEGORY_IDS.get(cat)
                if cat_id is None:
                    for name, cid in DOCLAYNET_CATEGORY_IDS.items():
                        if name.lower() == cat.lower():
                            cat_id = cid
                            break
            else:
                cat_id = int(cat)
                if not category_ids_are_one_indexed and 0 <= cat_id < 11:
                    cat_id = cat_id + 1

            if cat_id is None or cat_id < 1:
                continue

            box = [float(v) for v in bbox]
            if len(box) == 4 and box[2] <= 1.0 and box[3] <= 1.0:
                box = [box[0] * w, box[1] * h, box[2] * w, box[3] * h]
            elif len(box) == 4 and box[2] > w * 0.99:
                x0, y0, x1, y1 = box
                box = [x0, y0, x1 - x0, y1 - y0]
            label_lines.append(_bbox_xywh_to_yolo(box, w, h, cat_id))

        (lbl_dir / f"{image_id}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8"
        )
        count += 1

    (output_dir / f"{split}.txt").write_text("\n".join(split_lines), encoding="utf-8")
    return count


def materialize_icdar_dev_to_yolo(output_dir: Path) -> int:
    """
    Download ICDAR 2023 DocLayNet dev set (~8 MB, 20 pages).

    NOTE: Public dev coco.json has images/categories only — NO layout annotations.
    Use for smoke-testing the detector, not mAP. For eval use --mode subset or competition-gt.
    """
    output_dir = Path(output_dir)
    raw_dir = output_dir / "icdar_dev_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "dev-dataset-public.zip"

    if not zip_path.exists():
        print(f"Downloading ICDAR dev set (~8 MB) from {ICDAR_DEV_URL}")
        urlretrieve(ICDAR_DEV_URL, zip_path)

    extract_dir = raw_dir / "extracted"
    if not extract_dir.exists() or not any(extract_dir.iterdir()):
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    # Find coco.json and PNG folder
    coco_files = list(extract_dir.rglob("coco.json"))
    if not coco_files:
        raise FileNotFoundError("coco.json not found in ICDAR dev archive")
    coco_path = coco_files[0]
    root = coco_path.parent
    png_dir = root / "PNG"
    if not png_dir.exists():
        png_dir = next(root.rglob("PNG"), root)

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in coco.get("images", [])}
    categories = {c["id"]: c["name"] for c in coco.get("categories", [])}
    annotations = coco.get("annotations", [])

    split = "val"
    img_dir = output_dir / "images" / split
    lbl_dir = output_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    anns_by_image: dict[int, list] = {}
    for ann in annotations:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    split_lines: list[str] = []
    for image_id, meta in images.items():
        fname = meta["file_name"]
        src = png_dir / fname
        if not src.exists():
            candidates = list(png_dir.rglob(fname))
            if not candidates:
                continue
            src = candidates[0]

        dst = img_dir / fname
        shutil.copy2(src, dst)
        split_lines.append(str(dst.relative_to(output_dir)).replace("\\", "/"))

        w, h = meta.get("width", 1025), meta.get("height", 1025)
        label_lines: list[str] = []
        for ann in anns_by_image.get(image_id, []):
            cat_name = categories.get(ann["category_id"], "")
            cat_id = DOCLAYNET_CATEGORY_IDS.get(cat_name)
            if cat_id is None:
                continue
            x, y, bw, bh = ann["bbox"]
            label_lines.append(_bbox_xywh_to_yolo([x, y, bw, bh], w, h, cat_id))

        (lbl_dir / Path(fname).with_suffix(".txt").name).write_text(
            "\n".join(label_lines), encoding="utf-8"
        )

    (output_dir / f"{split}.txt").write_text("\n".join(split_lines), encoding="utf-8")
    labeled = sum(1 for p in lbl_dir.glob("*.txt") if p.stat().st_size > 0)
    if labeled == 0:
        print(
            "WARNING: No layout labels written — ICDAR dev set has no public GT. "
            "mAP eval requires --mode subset or competition-gt."
        )
    return len(split_lines)


def materialize_competition_with_gt(
    output_dir: Path,
    max_samples: int = 50,
) -> int:
    """
    Download ICDAR competition images + ground-truth (~400 MB total).
    Materializes labeled val subset for COCO mAP evaluation.
    """
    from urllib.request import urlretrieve

    output_dir = Path(output_dir)
    raw_dir = output_dir / "competition_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    img_zip = raw_dir / "competition-dataset-public.zip"
    gt_zip = raw_dir / "competition_dataset_groundtruth.zip"

    if not img_zip.exists():
        print(f"Downloading competition images (~205 MB)...")
        urlretrieve(ICDAR_COMP_IMAGES_URL, img_zip)
    if not gt_zip.exists():
        print(f"Downloading competition ground truth (~205 MB)...")
        urlretrieve(ICDAR_COMP_GT_URL, gt_zip)

    img_extract = raw_dir / "images_extracted"
    gt_extract = raw_dir / "gt_extracted"
    if not img_extract.exists() or not any(img_extract.iterdir()):
        with zipfile.ZipFile(img_zip, "r") as zf:
            zf.extractall(img_extract)
    if not gt_extract.exists() or not any(gt_extract.iterdir()):
        with zipfile.ZipFile(gt_zip, "r") as zf:
            zf.extractall(gt_extract)

    coco_files = list(gt_extract.rglob("coco.json"))
    if not coco_files:
        raise FileNotFoundError("coco.json not found in competition ground-truth zip")
    coco = json.loads(coco_files[0].read_text(encoding="utf-8"))
    if not coco.get("annotations"):
        raise ValueError("competition GT coco.json has no annotations")

    png_dir = next(img_extract.rglob("PNG"), img_extract)
    images = {img["id"]: img for img in coco["images"]}
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_image: dict[int, list] = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    split = "val"
    img_dir = output_dir / "images" / split
    lbl_dir = output_dir / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    split_lines: list[str] = []
    count = 0
    for image_id, meta in images.items():
        if count >= max_samples:
            break
        fname = meta["file_name"]
        src = png_dir / fname
        if not src.exists():
            candidates = list(png_dir.rglob(fname))
            if not candidates:
                continue
            src = candidates[0]

        dst = img_dir / fname
        shutil.copy2(src, dst)
        split_lines.append(str(dst.relative_to(output_dir)).replace("\\", "/"))

        w, h = meta.get("width", 1025), meta.get("height", 1025)
        label_lines: list[str] = []
        for ann in anns_by_image.get(image_id, []):
            cat_name = categories.get(ann["category_id"], "")
            cat_id = DOCLAYNET_CATEGORY_IDS.get(cat_name)
            if cat_id is None:
                continue
            x, y, bw, bh = ann["bbox"]
            label_lines.append(_bbox_xywh_to_yolo([x, y, bw, bh], w, h, cat_id))

        (lbl_dir / Path(fname).with_suffix(".txt").name).write_text(
            "\n".join(label_lines), encoding="utf-8"
        )
        count += 1

    (output_dir / f"{split}.txt").write_text("\n".join(split_lines), encoding="utf-8")
    print(f"Wrote {count} pages with layout labels for mAP eval.")
    return count
