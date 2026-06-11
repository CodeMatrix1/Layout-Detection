"""Optional post-processing/refinement for detected layout regions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from .doclaynet.constants import DOCLAYNET_CATEGORY_COLORS, DOCLAYNET_CATEGORY_IDS
from .layout import bbox_iou
from .layout_detector import DetectedRegion, doclaynet_class_name
from .models import BBox
from .vlm_refinement import (
    ALLOWED_VLM_CLASS_FLIPS,
    FireworksVLRefiner,
    HuggingFaceRemoteVLRefiner,
    LocalQwen3VLRefiner,
    OllamaVLRefiner,
    OpenRouterQwenVLRefiner,
    VLM_LAYOUT_REFINEMENT_PROMPT,
    build_vlm_refinement_user_prompt,
)


def _intersection_area(a: BBox, b: BBox) -> float:
    """Return the shared area between two boxes."""
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def _containment(inner: BBox, outer: BBox) -> float:
    """Return how much of inner is covered by outer."""
    return _intersection_area(inner, outer) / max(1.0, inner.area)


def _debug(enabled: bool, message: str) -> None:
    """Print refinement debug messages when enabled."""
    if enabled:
        print(f"[refinement] {message}")


def _page_shape_map(pages: list[Any] | None) -> dict[int, tuple[int, int]]:
    """Map page index to width/height from PageImage-like objects."""
    if not pages:
        return {}
    return {
        int(page.page_index): (int(page.width), int(page.height))
        for page in pages
        if hasattr(page, "page_index")
    }


def _page_image_map(pages: list[Any] | None) -> dict[int, Any]:
    """Map page index to BGR page image arrays."""
    if not pages:
        return {}
    return {
        int(page.page_index): page.image
        for page in pages
        if hasattr(page, "page_index") and hasattr(page, "image")
    }


def _clamp_region(region: DetectedRegion, width: int, height: int) -> DetectedRegion:
    """Clamp a region box to page bounds."""
    b = region.bbox
    clamped = BBox(
        max(0.0, min(b.x0, width)),
        max(0.0, min(b.y0, height)),
        max(0.0, min(b.x1, width)),
        max(0.0, min(b.y1, height)),
    )
    return replace(region, bbox=clamped)


def clamp_regions_to_pages(
    regions: list[DetectedRegion],
    pages: list[Any] | None,
) -> list[DetectedRegion]:
    """Clamp all regions when page dimensions are available."""
    shapes = _page_shape_map(pages)
    if not shapes:
        return regions

    out: list[DetectedRegion] = []
    for region in regions:
        shape = shapes.get(region.page_index)
        if not shape:
            out.append(region)
            continue
        out.append(_clamp_region(region, *shape))
    return out


def suppress_nested_same_class_regions(
    regions: list[DetectedRegion],
    containment_threshold: float = 0.88,
) -> list[DetectedRegion]:
    """
    Remove nested same-class boxes when one is mostly inside another.

    This is a deterministic stand-in for the VLM "remove duplicate/nested boxes"
    action and is safe to run without looking at ground truth.
    """
    keep = [True] * len(regions)
    names = [doclaynet_class_name(r.class_name) for r in regions]

    for i, a in enumerate(regions):
        if not keep[i]:
            continue
        for j, b in enumerate(regions):
            if i == j or not keep[j] or a.page_index != b.page_index:
                continue
            if names[i] != names[j]:
                continue

            a_in_b = _containment(a.bbox, b.bbox)
            b_in_a = _containment(b.bbox, a.bbox)
            if max(a_in_b, b_in_a) < containment_threshold:
                continue

            if a.confidence > b.confidence:
                keep[j] = False
            elif b.confidence > a.confidence:
                keep[i] = False
                break
            elif a.bbox.area >= b.bbox.area:
                keep[j] = False
            else:
                keep[i] = False
                break

    return [region for region, should_keep in zip(regions, keep) if should_keep]


def _overlap_clusters(
    regions: list[DetectedRegion],
    iou_threshold: float = 0.35,
) -> list[list[int]]:
    """Return groups of overlapping prediction indices."""
    clusters: list[list[int]] = []
    used: set[int] = set()

    for i, anchor in enumerate(regions):
        if i in used:
            continue
        cluster = [i]
        for j, other in enumerate(regions):
            if i == j or other.page_index != anchor.page_index:
                continue
            if bbox_iou(anchor.bbox, other.bbox) >= iou_threshold:
                cluster.append(j)

        if len(cluster) < 2:
            continue
        used.update(cluster)
        clusters.append(cluster)
    return clusters


def _line_center_inside(line: Any, box: BBox) -> bool:
    """Return whether an OCR line center falls inside a region box."""
    return (
        line.bbox.center_x >= box.x0
        and line.bbox.center_x <= box.x1
        and line.bbox.center_y >= box.y0
        and line.bbox.center_y <= box.y1
    )


def _ocr_payload_for_box(
    region: DetectedRegion,
    ocr_lines: list[Any] | None,
    *,
    max_lines: int = 8,
    max_chars: int = 300,
) -> dict[str, Any]:
    """Collect capped OCR text whose line centers fall inside a region."""
    if not ocr_lines:
        return {
            "ocr_text": "",
            "ocr_line_count": 0,
        }

    lines = [
        line
        for line in ocr_lines
        if getattr(line, "page_index", None) == region.page_index
        and _line_center_inside(line, region.bbox)
    ]
    lines.sort(key=lambda line: (line.bbox.y0, line.bbox.x0))
    selected = lines[:max_lines]
    text = " ".join(str(line.text).strip() for line in selected if str(line.text).strip())
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return {
        "ocr_text": text,
        "ocr_line_count": len(lines),
        "ocr_first_line": str(lines[0].text).strip() if lines else "",
        "ocr_last_line": str(lines[-1].text).strip() if lines else "",
    }


def _overlapping_box_ids(
    regions: list[DetectedRegion],
    idx: int,
    *,
    iou_threshold: float,
) -> list[str]:
    """Return box_ids for all same-page regions overlapping the given index."""
    region = regions[idx]
    overlaps = [
        f"b{other_idx}"
        for other_idx, other in enumerate(regions)
        if other_idx != idx
        and other.page_index == region.page_index
        and bbox_iou(region.bbox, other.bbox) >= iou_threshold
    ]
    return sorted(overlaps, key=lambda box_id: int(box_id[1:]))


def _expand_overlap_candidates(
    regions: list[DetectedRegion],
    indices: list[int],
    page_index: int,
    overlap_iou_threshold: float,
) -> list[int]:
    """Include every overlap partner on the page, even when both are high confidence."""
    selected = set(indices)
    page_indices = [
        idx for idx, region in enumerate(regions) if region.page_index == page_index
    ]
    for idx in page_indices:
        for other_idx in page_indices:
            if idx >= other_idx:
                continue
            if bbox_iou(regions[idx].bbox, regions[other_idx].bbox) < overlap_iou_threshold:
                continue
            if idx in selected or other_idx in selected:
                selected.add(idx)
                selected.add(other_idx)
    return sorted(selected)


def _finalize_candidate_indices(
    regions: list[DetectedRegion],
    indices: list[int],
    page_index: int,
    *,
    overlap_iou_threshold: float,
) -> list[int]:
    """Include every overlap partner referenced by a candidate until stable."""
    selected = set(indices)
    changed = True
    while changed:
        changed = False
        for idx in list(selected):
            region = regions[idx]
            if region.page_index != page_index:
                continue
            for partner_id in _overlapping_box_ids(
                regions,
                idx,
                iou_threshold=overlap_iou_threshold,
            ):
                partner_idx = int(partner_id[1:])
                if partner_idx not in selected:
                    selected.add(partner_idx)
                    changed = True
    return sorted(selected)


def _horizontal_position(center_x: float, page_width: int) -> str:
    """Map box center x to a coarse left/center/right page band."""
    if page_width <= 0:
        return "unknown"
    ratio = center_x / page_width
    if ratio < 0.33:
        return "left"
    if ratio > 0.67:
        return "right"
    return "center"


def _vertical_position(center_y: float, page_height: int) -> str:
    """Map box center y to a coarse top/body/bottom page band."""
    if page_height <= 0:
        return "unknown"
    if center_y < page_height * 0.12:
        return "top_margin"
    if center_y > page_height * 0.88:
        return "bottom_margin"
    return "body"


def _candidate_payload(
    regions: list[DetectedRegion],
    indices: list[int],
    *,
    page_width: int,
    page_height: int,
    overlap_iou_threshold: float,
    ocr_lines: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Build slim VLM candidate metadata for prompts and reports."""
    candidate_box_ids = {f"b{idx}" for idx in indices}
    boxes = []
    for idx in indices:
        region = regions[idx]
        b = region.bbox
        overlaps_with = [
            box_id
            for box_id in _overlapping_box_ids(
                regions,
                idx,
                iou_threshold=overlap_iou_threshold,
            )
            if box_id in candidate_box_ids
        ]
        center_x = (b.x0 + b.x1) / 2
        center_y = (b.y0 + b.y1) / 2
        ocr_payload = _ocr_payload_for_box(region, ocr_lines)
        boxes.append(
            {
                "box_id": f"b{idx}",
                "class_name": doclaynet_class_name(region.class_name),
                "vertical_position": _vertical_position(center_y, page_height),
                "horizontal_position": _horizontal_position(center_x, page_width),
                "ocr_text": ocr_payload.get("ocr_text", ""),
                "overlaps_with": overlaps_with,
            }
        )
    return boxes


def _page_candidate_indices(
    regions: list[DetectedRegion],
    page_index: int,
    *,
    overlap_iou_threshold: float,
    low_confidence_threshold: float,
) -> tuple[list[int], list[str], set[int]]:
    """Select overlapping and low-confidence boxes for page-level VLM review."""
    selected: set[int] = set()
    overlapping: set[int] = set()
    reasons: set[str] = set()

    page_indices = [
        idx for idx, region in enumerate(regions) if region.page_index == page_index
    ]

    # Overlap pairs: always include both boxes, regardless of confidence.
    for pos, idx in enumerate(page_indices):
        region = regions[idx]
        for other_idx in page_indices[pos + 1 :]:
            if bbox_iou(region.bbox, regions[other_idx].bbox) >= overlap_iou_threshold:
                selected.add(idx)
                selected.add(other_idx)
                overlapping.add(idx)
                overlapping.add(other_idx)
                reasons.add("overlap")

    for idx in page_indices:
        if regions[idx].confidence <= low_confidence_threshold:
            selected.add(idx)
            reasons.add("low_confidence")

    return sorted(selected), sorted(reasons), overlapping


def _draw_vlm_label(image, text: str, x: int, y: int, bg_color_bgr: tuple[int, int, int]) -> None:
    """Draw a compact label bar with white text above a box corner."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    label_height = text_height + baseline + 6
    x = max(0, x)
    y = max(label_height, y)
    cv2.rectangle(
        image,
        (x, y - label_height),
        (x + text_width + 6, y),
        bg_color_bgr,
        -1,
    )
    cv2.putText(
        image,
        text,
        (x + 3, y - baseline - 2),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def _page_for_vlm_input(
    page_image,
    regions: list[DetectedRegion],
    page_index: int,
    candidate_indices: list[int],
):
    """Draw every page prediction; label only VLM candidates (id + class, no confidence)."""
    from PIL import Image
    import cv2

    annotated = page_image.copy()
    height, width = annotated.shape[:2]
    gray = (160, 160, 160)

    for idx, region in enumerate(regions):
        if region.page_index != page_index:
            continue
        b = region.bbox
        x0 = max(0, min(int(b.x0), width - 1))
        y0 = max(0, min(int(b.y0), height - 1))
        x1 = max(x0 + 1, min(int(b.x1), width))
        y1 = max(y0 + 1, min(int(b.y1), height))
        cv2.rectangle(annotated, (x0, y0), (x1, y1), gray, 1)

    for idx in candidate_indices:
        region = regions[idx]
        b = region.bbox
        x0 = max(0, min(int(b.x0), width - 1))
        y0 = max(0, min(int(b.y0), height - 1))
        x1 = max(x0 + 1, min(int(b.x1), width))
        y1 = max(y0 + 1, min(int(b.y1), height))
        class_name = doclaynet_class_name(region.class_name)
        color = DOCLAYNET_CATEGORY_COLORS.get(class_name, (0, 0, 255))
        cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 2)
        _draw_vlm_label(annotated, f"b{idx} {class_name}", x0, y0, color)

    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _region_with_class(
    region: DetectedRegion,
    class_name: str,
) -> DetectedRegion:
    """Return a region with a mapped DocLayNet class name/id."""
    class_id = DOCLAYNET_CATEGORY_IDS.get(class_name, region.class_id + 1) - 1
    return replace(
        region,
        class_name=class_name,
        class_id=class_id,
    )


def _has_overlap_with_another_region(
    regions: list[DetectedRegion],
    idx: int,
    *,
    iou_threshold: float,
) -> bool:
    """Return whether a region overlaps another box on the same page."""
    return bool(_overlapping_box_ids(regions, idx, iou_threshold=iou_threshold))


def _apply_vlm_plan(
    regions: list[DetectedRegion],
    plan: Any,
    *,
    overlap_iou_threshold: float = 0.35,
    debug: bool = False,
    class_changes: list[dict[str, Any]] | None = None,
) -> list[DetectedRegion]:
    """Apply modify/remove decisions, allowing remove only for overlapping boxes."""
    out = list(regions)
    remove: set[int] = set()
    if isinstance(plan, dict):
        decisions = plan.get("decisions") or []
    elif isinstance(plan, list):
        decisions = plan
    else:
        decisions = []
    if not isinstance(decisions, list):
        decisions = []

    for decision in decisions:
        if not isinstance(decision, dict):
            continue
        box_id = str(decision.get("box_id", ""))
        if not box_id.startswith("b") or not box_id[1:].isdigit():
            continue
        idx = int(box_id[1:])
        if idx >= len(out):
            continue
        action = decision.get("action")
        class_name = decision.get("class_name")
        if action == "remove":
            if not _has_overlap_with_another_region(
                out,
                idx,
                iou_threshold=overlap_iou_threshold,
            ):
                _debug(
                    debug,
                    f"ignored VLM remove b{idx}: no overlapping region "
                    f"(IoU < {overlap_iou_threshold})",
                )
                continue
            remove.add(idx)
        elif action == "modify" and class_name in DOCLAYNET_CATEGORY_IDS:
            old_class = doclaynet_class_name(out[idx].class_name)
            if (old_class, class_name) not in ALLOWED_VLM_CLASS_FLIPS:
                _debug(debug, f"ignored VLM class flip b{idx}: {old_class}->{class_name}")
                continue
            if class_name != old_class:
                out[idx] = _region_with_class(out[idx], class_name)
                if class_changes is not None:
                    class_changes.append(
                        {
                            "box_id": f"b{idx}",
                            "action": "modify",
                            "from_class": old_class,
                            "to_class": class_name,
                        }
                    )
                _debug(debug, f"applied VLM class flip b{idx}: {old_class}->{class_name}")

    for idx in sorted(remove):
        if class_changes is not None:
            class_changes.append(
                {
                    "box_id": f"b{idx}",
                    "action": "remove",
                    "from_class": doclaynet_class_name(out[idx].class_name),
                    "to_class": None,
                }
            )

    return [region for idx, region in enumerate(out) if idx not in remove]


def _save_vlm_input_artifacts(
    vlm_inputs_dir: Path,
    basename: str,
    page_index: int,
    *,
    system_prompt: str,
    user_prompt: str,
    annotated_image,
) -> dict[str, str]:
    """Persist annotated page image and full text prompts for inspection."""
    images_dir = vlm_inputs_dir / "images"
    prompts_dir = vlm_inputs_dir / "prompts"
    images_dir.mkdir(parents=True, exist_ok=True)
    prompts_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{basename}_page{page_index}"
    image_path = images_dir / f"{stem}_annotated.png"
    prompt_path = prompts_dir / f"{stem}_prompt.txt"
    annotated_image.save(image_path)
    prompt_path.write_text(
        f"=== SYSTEM ===\n{system_prompt}\n\n=== USER ===\n{user_prompt}\n",
        encoding="utf-8",
    )
    return {
        "annotated_image": str(image_path),
        "prompt_file": str(prompt_path),
    }


def _create_vlm_refiner(vlm_cfg: dict[str, Any], *, debug: bool = False):
    """Instantiate the configured VLM refiner backend."""
    provider = vlm_cfg.get("provider", "openrouter")
    supported = {
        "fireworks",
        "openrouter",
        "ollama",
        "huggingface-remote",
        "transformers",
        "local",
        "huggingface",
    }
    if provider not in supported:
        raise ValueError(f"Unsupported VLM provider: {vlm_cfg.get('provider')}")
    if provider == "fireworks":
        return FireworksVLRefiner(
            model_id=vlm_cfg.get("model", "accounts/fireworks/models/llama-v3p2-11b-vision-instruct"),
            api_key=vlm_cfg.get("api_key"),
            max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
            debug=debug,
        )
    if provider == "openrouter":
        return OpenRouterQwenVLRefiner(
            model_id=vlm_cfg.get("model", "qwen/qwen-2.5-vl-7b-instruct:free"),
            api_key=vlm_cfg.get("api_key"),
            max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
            debug=debug,
        )
    if provider == "ollama":
        return OllamaVLRefiner(
            model_id=vlm_cfg.get("model", "llava:7b"),
            base_url=vlm_cfg.get("base_url"),
            max_new_tokens=vlm_cfg.get("max_new_tokens", 256),
            debug=debug,
        )
    if provider == "huggingface-remote":
        return HuggingFaceRemoteVLRefiner(
            model_id=vlm_cfg.get("model", "Qwen/Qwen2.5-VL-7B-Instruct"),
            inference_provider=vlm_cfg.get("inference_provider", "auto"),
            token=vlm_cfg.get("hf_token") or vlm_cfg.get("api_key"),
            max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
            timeout=float(vlm_cfg.get("timeout", 120)),
            debug=debug,
        )
    return LocalQwen3VLRefiner(
        model_id=vlm_cfg.get("model", "Qwen/Qwen3-VL-8B-Instruct"),
        token=vlm_cfg.get("hf_token"),
        max_new_tokens=vlm_cfg.get("max_new_tokens", 512),
        dtype=vlm_cfg.get("dtype", "auto"),
        device_map=vlm_cfg.get("device_map", "auto"),
        debug=debug,
    )


def refine_regions_with_qwen(
    regions: list[DetectedRegion],
    pages: list[Any] | None,
    config: dict[str, Any],
    ocr_lines: list[Any] | None = None,
    class_changes: list[dict[str, Any]] | None = None,
    vlm_candidates: list[dict[str, Any]] | None = None,
    vlm_inputs_dir: Path | None = None,
    vlm_input_basename: str | None = None,
) -> list[DetectedRegion]:
    """Build VLM inputs for flagged boxes; call the VLM only when enabled."""
    vlm_cfg = config.get("vlm", {})
    debug = bool(config.get("debug", False) or vlm_cfg.get("debug", False))
    vlm_enabled = bool(vlm_cfg.get("enabled", False))
    images = _page_image_map(pages)
    if not images:
        _debug(debug, "VLM skipped: no page images")
        return regions

    refiner = None
    if vlm_enabled:
        provider = vlm_cfg.get("provider", "openrouter")
        _debug(
            debug,
            "VLM enabled "
            f"provider={provider} "
            f"model={vlm_cfg.get('model', 'Qwen/Qwen3-VL-8B-Instruct')}",
        )
        refiner = _create_vlm_refiner(vlm_cfg, debug=debug)
    else:
        _debug(debug, "VLM disabled (null step): capturing inputs only")

    refined = list(regions)
    shapes = _page_shape_map(pages)
    calls = 0
    low_confidence_threshold = config.get("vlm_low_confidence_threshold", 0.45)
    overlap_iou_threshold = config.get("vlm_cluster_iou_threshold", 0.35)
    max_vlm_calls = int(config.get("max_vlm_clusters", 1))

    for page_index in sorted(images):
        if vlm_enabled and calls >= max_vlm_calls:
            _debug(debug, f"VLM call limit reached: {calls}/{max_vlm_calls}")
            break
        candidate_indices, reasons, _ = _page_candidate_indices(
            refined,
            page_index,
            overlap_iou_threshold=overlap_iou_threshold,
            low_confidence_threshold=low_confidence_threshold,
        )
        candidate_indices = _expand_overlap_candidates(
            refined,
            candidate_indices,
            page_index,
            overlap_iou_threshold,
        )
        candidate_indices = _finalize_candidate_indices(
            refined,
            candidate_indices,
            page_index,
            overlap_iou_threshold=overlap_iou_threshold,
        )
        _debug(
            debug,
            f"VLM page scan page={page_index}: candidates={len(candidate_indices)} "
            f"reasons={','.join(reasons) if reasons else 'none'}",
        )
        if not candidate_indices:
            continue

        page_image = images.get(page_index)
        if page_image is None:
            _debug(debug, f"VLM skipped page {page_index}: page image missing")
            continue
        width, height = shapes.get(page_index, (0, 0))
        candidate_boxes = _candidate_payload(
            refined,
            candidate_indices,
            page_width=width,
            page_height=height,
            overlap_iou_threshold=overlap_iou_threshold,
            ocr_lines=ocr_lines,
        )
        user_prompt = build_vlm_refinement_user_prompt(
            page_index=page_index,
            page_width=width,
            page_height=height,
            candidate_boxes=candidate_boxes,
            candidate_sources=reasons,
        )
        annotated_image = _page_for_vlm_input(
            page_image,
            refined,
            page_index,
            candidate_indices,
        )
        artifact_paths: dict[str, str] = {}
        if vlm_inputs_dir and vlm_input_basename:
            artifact_paths = _save_vlm_input_artifacts(
                vlm_inputs_dir,
                vlm_input_basename,
                page_index,
                system_prompt=VLM_LAYOUT_REFINEMENT_PROMPT,
                user_prompt=user_prompt,
                annotated_image=annotated_image,
            )

        call_record = {
            "page_index": page_index,
            "selection_reasons": reasons,
            "candidate_count": len(candidate_indices),
            "vlm_enabled": vlm_enabled,
            "vlm_applied": False,
            "candidates": candidate_boxes,
            **artifact_paths,
        }
        if vlm_candidates is not None:
            vlm_candidates.append(call_record)

        if not vlm_enabled:
            _debug(
                debug,
                f"VLM null step page={page_index}: saved input, skipped API call",
            )
            continue

        _debug(
            debug,
            f"VLM call {calls + 1}: page={page_index} full_page boxes={len(candidate_indices)}",
        )
        try:
            plan = refiner.refine(annotated_image, user_prompt)
        except Exception as exc:
            _debug(debug, f"VLM call {calls + 1} failed: {exc}")
            print(f"[refinement] VLM call {calls + 1} failed on page {page_index}: {exc}")
            continue
        calls += 1
        call_record["vlm_applied"] = True
        if isinstance(plan, dict):
            decisions = plan.get("decisions") or []
            decision_count = len(decisions) if isinstance(decisions, list) else 0
            plan_shape = "object"
        elif isinstance(plan, list):
            decision_count = len(plan)
            plan_shape = "list"
        else:
            decision_count = 0
            plan_shape = type(plan).__name__
        _debug(
            debug,
            f"VLM call {calls} returned {plan_shape} decisions={decision_count}",
        )
        before = len(refined)
        refined = _apply_vlm_plan(
            refined,
            plan,
            overlap_iou_threshold=overlap_iou_threshold,
            debug=debug,
            class_changes=class_changes,
        )
        _debug(debug, f"VLM call {calls} applied: regions {before}->{len(refined)}")

    _debug(debug, f"VLM calls made: {calls}")
    return refined


def refine_detected_regions(
    regions: list[DetectedRegion],
    pages: list[Any] | None = None,
    config: dict[str, Any] | None = None,
    ocr_lines: list[Any] | None = None,
    class_changes: list[dict[str, Any]] | None = None,
    vlm_candidates: list[dict[str, Any]] | None = None,
    vlm_inputs_dir: Path | None = None,
    vlm_input_basename: str | None = None,
) -> list[DetectedRegion]:
    """Apply optional rules/VLM-ready refinement to detector regions."""
    cfg = config or {}
    debug = bool(cfg.get("debug", False) or cfg.get("vlm", {}).get("debug", False))
    if not cfg.get("enabled", False):
        _debug(debug, "disabled")
        return regions

    _debug(debug, f"enabled: input regions={len(regions)}")
    refined = clamp_regions_to_pages(regions, pages)
    _debug(debug, f"clamped regions={len(refined)}")

    if cfg.get("suppress_nested_same_class", True):
        before = len(refined)
        refined = suppress_nested_same_class_regions(
            refined,
            containment_threshold=cfg.get("containment_threshold", 0.88),
        )
        _debug(debug, f"nested same-class suppression: {before}->{len(refined)}")

    pre_vlm = list(refined)
    try:
        refined = refine_regions_with_qwen(
            refined,
            pages,
            cfg,
            ocr_lines=ocr_lines,
            class_changes=class_changes,
            vlm_candidates=vlm_candidates,
            vlm_inputs_dir=vlm_inputs_dir,
            vlm_input_basename=vlm_input_basename,
        )
    except Exception as exc:
        _debug(debug, f"VLM refinement failed; keeping deterministic output: {exc}")
        print(f"[refinement] VLM refinement failed; keeping deterministic output: {exc}")
        refined = pre_vlm
    _debug(debug, f"output regions={len(refined)}")

    return refined
