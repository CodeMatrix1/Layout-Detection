"""COCO-style mAP evaluation for DocLayNet (ICDAR leaderboard metric)."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..layout_detector import DetectedRegion, LayoutDetector, doclaynet_class_name
from ..layout_refinement import refine_detected_regions
from ..models import PageImage
from ..ocr import OCRExtractor
from .constants import (
    DOCLAYNET_CATEGORIES,
    DOCLAYNET_CATEGORY_COLORS,
    DOCLAYNET_CATEGORY_IDS,
    LEADERBOARD_REFERENCE,
)
from .dataset import DocLayNetSample, build_coco_gt_from_samples, load_yolo_val_split


def regions_to_coco_detections(
    regions: list[DetectedRegion],
    image_id: int,
    score_key: str = "confidence",
) -> list[dict]:
    """Convert DetectedRegion list to COCO results format (bbox: x,y,w,h)."""
    dets: list[dict] = []
    for region in regions:
        cat_name = doclaynet_class_name(region.class_name)
        cat_id = DOCLAYNET_CATEGORY_IDS.get(cat_name)
        if cat_id is None:
            # Try case-insensitive
            for name, cid in DOCLAYNET_CATEGORY_IDS.items():
                if name.lower() == cat_name.lower():
                    cat_id = cid
                    break
        if cat_id is None:
            continue
        b = region.bbox
        dets.append(
            {
                "image_id": image_id,
                "category_id": cat_id,
                "mapped_class_name": _category_name(cat_id),
                "bbox": [b.x0, b.y0, b.width, b.height],
                "score": float(region.confidence),
            }
        )
    return dets


def evaluate_predictions_coco(
    gt_coco: dict,
    predictions: list[dict],
) -> dict[str, float]:
    """
    Compute COCO mAP @ IoU 0.50:0.95 and AP50 (ICDAR DocLayNet leaderboard metrics).
    Requires pycocotools.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        raise ImportError(
            "pycocotools required for leaderboard metrics. "
            "pip install pycocotools  (Windows: pip install pycocotools-windows)"
        ) from exc

    with tempfile.TemporaryDirectory() as tmp:
        gt_path = Path(tmp) / "gt.json"
        dt_path = Path(tmp) / "dt.json"
        gt_path.write_text(json.dumps(gt_coco), encoding="utf-8")
        dt_path.write_text(json.dumps(predictions), encoding="utf-8")

        coco_gt = COCO(str(gt_path))
        num_gt = len(gt_coco.get("annotations", []))
        if num_gt == 0:
            raise ValueError(
                "Ground-truth has 0 layout annotations — mAP cannot be computed. "
                "The ICDAR *dev* zip only includes images (no layout labels in coco.json). "
                "Re-download with labels:\n"
                "  python scripts/download_doclaynet.py --mode subset --max-samples 50\n"
                "Or use competition GT:\n"
                "  python scripts/download_doclaynet.py --mode competition-gt --max-samples 50"
            )
        if not predictions:
            return {
                "mAP_50_95": 0.0,
                "AP50": 0.0,
                "mAP_50_95_pct": 0.0,
                "AP50_pct": 0.0,
                "num_gt_annotations": num_gt,
                "num_predictions": 0,
            }
        coco_dt = coco_gt.loadRes(str(dt_path))
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        stats = coco_eval.stats
        # stats: AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl
        map_5095 = float(stats[0]) * 100
        ap50 = float(stats[1]) * 100
        if map_5095 < 0 or ap50 < 0:
            raise ValueError(
                "COCO eval returned invalid metrics (no matching GT/predictions). "
                f"GT annotations={num_gt}, predictions={len(predictions)}. "
                "Check category IDs and that label files exist under labels/{split}/."
            )
        per_class_ap = _per_category_ap(coco_eval, coco_gt)

    return {
        "mAP_50_95": map_5095 / 100,
        "AP50": ap50 / 100,
        "mAP_50_95_pct": map_5095,
        "AP50_pct": ap50,
        "num_gt_annotations": num_gt,
        "num_predictions": len(predictions),
        **per_class_ap,
    }


def _per_category_ap(coco_eval, coco_gt) -> dict[str, float]:
    """Extract per-class AP @ IoU 0.50:0.95 from COCOeval."""
    out: dict[str, float] = {}
    cat_ids = coco_gt.getCatIds()
    for cat_id in cat_ids:
        name = coco_gt.loadCats(cat_id)[0]["name"]
        # precision tensor: T x R x K x A x M
        precision = coco_eval.eval["precision"]
        if precision.size == 0:
            out[f"AP_{name}"] = 0.0
            continue
        cat_idx = cat_ids.index(cat_id)
        s = precision[:, :, cat_idx, 0, -1]
        s = s[s > -1]
        out[f"AP_{name}"] = float(np.mean(s)) if s.size else 0.0
    return out


def run_doclaynet_detection_eval(
    data_root: Path,
    detector: LayoutDetector,
    split: str = "val",
    max_samples: int | None = 50,
    output_dir: Path | None = None,
    print_boundaries: bool = False,
    save_overlays: bool = True,
    refinement_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run DocLayout-YOLO on DocLayNet val split and compute leaderboard metrics.
    """
    import cv2

    samples = load_yolo_val_split(data_root, split=split, max_samples=max_samples)
    if not samples:
        raise RuntimeError(f"No samples loaded from {data_root}")

    gt_coco = build_coco_gt_from_samples(samples)
    all_predictions: list[dict] = []
    detector_predictions: list[dict] = []
    vlm_class_changes: dict[str, list[dict[str, Any]]] = {}
    vlm_candidates_by_image: dict[str, dict[str, Any]] = {}
    vlm_errors: dict[str, str] = {}
    confusion: Counter[tuple[int, int]] = Counter()
    refinement_cfg = refinement_config or {}
    ocr_cfg = refinement_cfg.get("ocr", {})
    use_vlm_ocr_context = bool(refinement_cfg.get("vlm_ocr_context", True))
    refinement_enabled = bool(refinement_cfg.get("enabled", False))
    ocr_extractor = (
        OCRExtractor(
            lang=ocr_cfg.get("lang", "en"),
            use_angle_cls=ocr_cfg.get("use_angle_cls", True),
            min_confidence=ocr_cfg.get("min_confidence", 0.5),
        )
        if refinement_enabled and use_vlm_ocr_context
        else None
    )
    vlm_inputs_dir = Path(output_dir) / "vlm_inputs" if output_dir and refinement_enabled else None
    ocr_disabled_after_error = False

    for img_idx, sample in enumerate(samples):
        image_id = img_idx + 1
        bgr = cv2.imread(str(sample.image_path))
        if bgr is None:
            continue
        page = PageImage(
            page_index=0,
            image=bgr,
            width=sample.width,
            height=sample.height,
            dpi=0,
        )
        ocr_lines = None
        if ocr_extractor and not ocr_disabled_after_error:
            try:
                ocr_lines = ocr_extractor.extract_page(page)
            except Exception as exc:
                print(
                    "Warning: OCR context failed during DocLayNet eval; "
                    f"continuing without OCR text. Error: {exc}"
                )
                ocr_disabled_after_error = True
        regions = detector.detect_page(bgr, page_index=0)
        detector_regions = list(regions)
        detector_image_predictions = regions_to_coco_detections(
            detector_regions,
            image_id,
        )
        detector_predictions.extend(detector_image_predictions)
        if output_dir and save_overlays:
            overlay_dir = Path(output_dir) / "overlays"
            _save_sample_overlay(overlay_dir, sample, bgr, detector_regions)

        image_key = f"{image_id}:{sample.image_path.name}"
        image_class_changes: list[dict[str, Any]] = []
        image_vlm_candidates: list[dict[str, Any]] = []
        try:
            refined_regions = refine_detected_regions(
                regions,
                pages=[page],
                config=refinement_config,
                ocr_lines=ocr_lines,
                class_changes=image_class_changes,
                vlm_candidates=image_vlm_candidates,
                vlm_inputs_dir=vlm_inputs_dir,
                vlm_input_basename=image_key.replace(":", "_"),
            )
        except Exception as exc:
            print(
                f"Warning: refinement failed for image {image_id} "
                f"({sample.image_path.name}); using detector output. Error: {exc}"
            )
            refined_regions = detector_regions
            image_class_changes = []
            image_vlm_candidates = []
            vlm_errors[image_key] = str(exc)
        image_candidate_records: list[dict[str, Any]] = []
        for call in image_vlm_candidates:
            image_candidate_records.extend(call.get("candidates", []))
        candidate_count = len(image_candidate_records)
        print(
            f"  image {image_id} ({sample.image_path.name}): "
            f"vlm_candidates={candidate_count}"
        )
        vlm_class_changes[image_key] = image_class_changes
        vlm_candidates_by_image[image_key] = {
            "image_id": image_id,
            "filename": sample.image_path.name,
            "candidate_count": candidate_count,
            "vlm_candidates": image_candidate_records,
        }
        if print_boundaries:
            _print_sample_boundaries(image_id, sample, refined_regions)
        if output_dir and save_overlays:
            refined_overlay_dir = Path(output_dir) / "overlays_vlm_refinement"
            _save_sample_overlay(refined_overlay_dir, sample, bgr, refined_regions)
        image_predictions = regions_to_coco_detections(refined_regions, image_id)
        all_predictions.extend(image_predictions)
        confusion.update(_match_prediction_confusion(sample, image_predictions))

    metrics = evaluate_predictions_coco(gt_coco, all_predictions)

    row = {
        "split": split,
        "num_images": len(samples),
        "num_predictions": len(all_predictions),
        "mAP_50_95_pct": metrics["mAP_50_95_pct"],
        "AP50_pct": metrics["AP50_pct"],
        "leaderboard_metric": metrics["mAP_50_95_pct"],
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "doclaynet_predictions.json").write_text(
            json.dumps(all_predictions, indent=2), encoding="utf-8"
        )
        (output_dir / "doclaynet_detector_predictions.json").write_text(
            json.dumps(detector_predictions, indent=2), encoding="utf-8"
        )
        (output_dir / "doclaynet_vlm_class_changes.json").write_text(
            json.dumps(vlm_class_changes, indent=2), encoding="utf-8"
        )
        (output_dir / "doclaynet_vlm_candidates.json").write_text(
            json.dumps(vlm_candidates_by_image, indent=2), encoding="utf-8"
        )
        (output_dir / "doclaynet_vlm_errors.json").write_text(
            json.dumps(vlm_errors, indent=2), encoding="utf-8"
        )
        (output_dir / "doclaynet_gt_coco.json").write_text(
            json.dumps(gt_coco, indent=2), encoding="utf-8"
        )
        (output_dir / "doclaynet_metrics.json").write_text(
            json.dumps({**metrics, **row}, indent=2), encoding="utf-8"
        )
        (output_dir / "doclaynet_confusion.json").write_text(
            json.dumps(_confusion_payload(confusion), indent=2), encoding="utf-8"
        )

        leaderboard_lines = [
            "# DocLayNet detection — leaderboard comparison",
            "",
            f"| Metric | Your run | Reference (DocLayout-YOLO) |",
            f"|--------|----------|---------------------------|",
            f"| mAP @ IoU 0.50:0.95 | {metrics['mAP_50_95_pct']:.1f} | {LEADERBOARD_REFERENCE['DocLayout-YOLO (DocSynth pretrain, DocLayNet)']:.1f} |",
            f"| AP50 | {metrics['AP50_pct']:.1f} | {LEADERBOARD_REFERENCE['AP50 DocLayout-YOLO (DocSynth pretrain)']:.1f} |",
            "",
            "Reference values from DocLayout-YOLO paper (DocLayNet fine-tune).",
            "Use `juliozhao/DocLayout-YOLO-DocLayNet` weights for closer match.",
        ]
        (output_dir / "DOCLAYNET_LEADERBOARD.md").write_text(
            "\n".join(leaderboard_lines), encoding="utf-8"
        )

    return {
        "metrics": metrics,
        "summary": row,
        "predictions": all_predictions,
        "detector_predictions": detector_predictions,
        "vlm_class_changes": vlm_class_changes,
        "vlm_candidates": vlm_candidates_by_image,
        "vlm_errors": vlm_errors,
        "confusion": _confusion_payload(confusion),
    }


def _bbox_iou_xywh(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax1, ay1 = ax + aw, ay + ah
    bx1, by1 = bx + bw, by + bh
    ix0, iy0 = max(ax, bx), max(ay, by)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _match_prediction_confusion(
    sample: DocLayNetSample,
    predictions: list[dict],
    min_iou: float = 0.5,
) -> Counter[tuple[int, int]]:
    confusion: Counter[tuple[int, int]] = Counter()
    for pred in predictions:
        best_ann = None
        best_iou = 0.0
        for ann in sample.annotations:
            iou = _bbox_iou_xywh(pred["bbox"], ann["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_ann = ann
        if best_ann and best_iou >= min_iou:
            confusion[(int(pred["category_id"]), int(best_ann["category_id"]))] += 1
    return confusion


def _category_name(category_id: int) -> str:
    if 1 <= category_id <= len(DOCLAYNET_CATEGORIES):
        return DOCLAYNET_CATEGORIES[category_id - 1]
    return str(category_id)


def _confusion_payload(confusion: Counter[tuple[int, int]]) -> list[dict[str, Any]]:
    return [
        {
            "predicted_category_id": pred_id,
            "predicted_category": _category_name(pred_id),
            "matched_gt_category_id": gt_id,
            "matched_gt_category": _category_name(gt_id),
            "count": count,
        }
        for (pred_id, gt_id), count in sorted(
            confusion.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    ]


def _fmt_box(values: list[float] | tuple[float, ...]) -> str:
    return ", ".join(f"{v:.1f}" for v in values)


def _print_sample_boundaries(
    image_id: int,
    sample: DocLayNetSample,
    regions: list[DetectedRegion],
) -> None:
    print(
        f"\n[image {image_id}] {sample.image_path.name} "
        f"size={sample.width}x{sample.height}"
    )
    print(f"  ground_truth={len(sample.annotations)}")
    for ann_idx, ann in enumerate(sample.annotations, start=1):
        x, y, w, h = ann["bbox"]
        xyxy = [x, y, x + w, y + h]
        cat_name = ann.get("category_name", str(ann["category_id"]))
        print(
            f"    gt[{ann_idx:03d}] class={cat_name} "
            f"xyxy=({_fmt_box(xyxy)}) xywh=({_fmt_box([x, y, w, h])})"
        )

    print(f"  predictions={len(regions)}")
    for pred_idx, region in enumerate(
        sorted(regions, key=lambda r: r.confidence, reverse=True),
        start=1,
    ):
        b = region.bbox
        print(
            f"    pred[{pred_idx:03d}] mapped_class={doclaynet_class_name(region.class_name)} "
            f"conf={region.confidence:.3f} "
            f"xyxy=({_fmt_box([b.x0, b.y0, b.x1, b.y1])}) "
            f"xywh=({_fmt_box([b.x0, b.y0, b.width, b.height])})"
        )


def _draw_label(image, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    import cv2

    y = max(14, y)
    cv2.putText(
        image,
        text,
        (x, y - 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def _save_sample_overlay(
    output_dir: Path,
    sample: DocLayNetSample,
    image_bgr,
    regions: list[DetectedRegion],
) -> Path:
    import cv2

    output_dir.mkdir(parents=True, exist_ok=True)
    canvas = image_bgr.copy()

    for region in regions:
        b = region.bbox
        x0, y0, x1, y1 = map(round, [b.x0, b.y0, b.x1, b.y1])
        class_name = doclaynet_class_name(region.class_name)
        color = DOCLAYNET_CATEGORY_COLORS.get(class_name, (0, 0, 255))
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        label = f"{class_name} {region.confidence:.2f}"
        _draw_label(canvas, label, x0, y1 + 14, color)

    out_path = output_dir / f"{sample.image_path.stem}_boxes.png"
    cv2.imwrite(str(out_path), canvas)
    return out_path
