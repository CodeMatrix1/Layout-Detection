# Architecture

This project is a **document layout detection** pipeline. Domain logic lives in importable modules under `src/layout_pdf_rag/`; `scripts/` are thin CLI adapters; evaluation artifacts are written to `reports/doclaynet/`.

The layout follows a production-pipeline shape: explicit contracts for generated files, config-driven behavior, and small focused tests over brittle end-to-end model runs.

## System spine

```
inputs
  DocLayNet PNG pages (+ YOLO labels)
  optional: PDF pages rendered to images
        |
        v
core: src/layout_pdf_rag/
  layout_detector   YOLO inference → DetectedRegion list
  layout_refinement deterministic cleanup + VLM candidate selection
  vlm_refinement    optional class correction via vision LLM
  doclaynet/        dataset load, COCO conversion, mAP evaluation
  ocr               optional text inside candidate boxes (VLM context)
        |
        v
entry points: scripts/
  run_doclaynet_eval.py   primary eval flow
  run_pipeline.py         PDF render + detect (secondary)
  download_*.py           weights and dataset materialization
        |
        v
artifacts: reports/doclaynet/
  metrics, predictions, confusion, VLM candidates, overlays, vlm_inputs/
```

## Detection flow (DocLayNet eval)

```mermaid
flowchart TD
  A[Load val image] --> B[LayoutDetector.detect_page]
  B --> C[refine_detected_regions]
  C --> D{refinement enabled?}
  D -- no --> G[regions_to_coco_detections]
  D -- yes --> E[clamp + suppress nested same-class]
  E --> F[select VLM candidates per page]
  F --> H{vlm.enabled?}
  H -- no --> I[save vlm_inputs, skip API]
  H -- yes --> J[VLM refine + apply decisions]
  I --> G
  J --> G
  G --> K[COCO mAP + write reports]
```

### Stage responsibilities

| Stage | Module | What it does |
|-------|--------|--------------|
| Inference | `layout_detector.py` | Lazy-load DocLayout-YOLO; map YOLO class ids to DocLayNet names; return `DetectedRegion` per box. |
| Clamp | `layout_refinement.py` | Clip boxes to page width/height. |
| Nested suppression | `layout_refinement.py` | Remove same-class boxes when one is mostly contained in another (`containment_threshold`). |
| Candidate selection | `layout_refinement.py` | Pick overlap pairs (IoU ≥ `vlm_cluster_iou_threshold`) and low-confidence boxes; expand overlap partners transitively. |
| VLM refinement | `vlm_refinement.py` + `layout_refinement.py` | Send full-page image + slim candidate JSON; apply allowed class flips and overlap-gated removals. |
| Metrics | `doclaynet/evaluation.py` | Build COCO GT from YOLO labels; score predictions with `pycocotools`; write reports. |

## Core modules

`src/layout_pdf_rag/` owns reusable behavior. No argparse or file I/O side effects in hot paths beyond explicit artifact helpers.

| Module | Responsibility |
|--------|----------------|
| `layout_detector.py` | DocLayout-YOLO wrapper; `DetectedRegion` dataclass; HuggingFace weight resolution. |
| `layout_refinement.py` | Deterministic refinement, VLM candidate building, annotated input images, apply VLM decisions. |
| `vlm_refinement.py` | VLM prompt/schema, provider adapters (OpenRouter, Fireworks, Ollama, local HF). |
| `doclaynet/constants.py` | DocLayNet category ids, colors, YOLO→DocLayNet name mapping. |
| `doclaynet/dataset.py` | Load YOLO val split; build COCO ground truth. |
| `doclaynet/evaluation.py` | End-to-end eval loop, overlays, report serialization. |
| `ocr.py` | PaddleOCR line extraction; used for `ocr_text` inside VLM candidates. |
| `pdf_render.py` | Render PDF pages to BGR images (secondary PDF path). |
| `models.py` | Shared types: `BBox`, `PageImage`, `OCRLine`. |
| `config.py` | Load `config/default.yaml`. |

### Legacy / out of scope for detection docs

These modules still exist in the package but are **not part of the detection-focused workflow**:

| Module | Note |
|--------|------|
| `chunking.py` | Text chunking strategies |
| `embedding.py` / `retrieval.py` | Vector index and search |
| `pipeline.py` | Full PDF pipeline including chunking; uses the same detector/refinement path for boxes |

## Data types

### `DetectedRegion`

```python
page_index: int
class_name: str      # DocLayNet label
class_id: int
bbox: BBox           # x0, y0, x1, y1 in page pixels
confidence: float
```

### VLM candidate record (prompt + JSON report)

```json
{
  "box_id": "b17",
  "class_name": "Section-header",
  "vertical_position": "top_margin",
  "horizontal_position": "left",
  "ocr_text": "...",
  "overlaps_with": ["b13"]
}
```

`overlaps_with` lists only other candidates in the same page batch. Partners are included transitively before the record is built.

### COCO detection (predictions file)

```json
{
  "image_id": 1,
  "category_id": 8,
  "bbox": [x, y, width, height],
  "score": 0.91
}
```

Ground truth uses the same COCO bbox format, generated from normalized YOLO labels.

## Command adapters

| Script | Role |
|--------|------|
| `run_doclaynet_eval.py` | Primary entry: load config, run eval, clear stale reports, print mAP. |
| `download_doclaynet.py` | Materialize labelled DocLayNet subset (`images/`, `labels/`, `val.txt`). |
| `download_model_weights.py` | Cache configured YOLO checkpoint. |
| `build_doclaynet_ideal_boxes.py` | Draw GT boxes for visual inspection. |
| `run_pipeline.py` | PDF → render → detect → refine → optional viz (secondary). |

## Artifact contracts

Outputs under `reports/doclaynet/` are regenerated by `run_doclaynet_eval.py` (unless `--no-clear`).

### Inputs

| Path | Contract |
|------|----------|
| `data/doclaynet/images/val/*.png` | Evaluation page images. |
| `data/doclaynet/labels/val/*.txt` | YOLO labels: `class cx cy w h` (normalized, 0-indexed). |
| `data/doclaynet/val.txt` | Relative image paths, one per line. |

### Generated reports

| Path | Contract |
|------|----------|
| `doclaynet_gt_coco.json` | COCO GT built from local YOLO labels; must have >0 annotations for mAP. |
| `doclaynet_predictions.json` | Refined model detections in COCO results format. |
| `doclaynet_detector_predictions.json` | Raw detector output before refinement. |
| `doclaynet_metrics.json` | `mAP_50_95`, `AP50`, counts, split metadata. |
| `doclaynet_confusion.json` | `(gt_class, pred_class)` counts for IoU-matched pairs. |
| `doclaynet_vlm_candidates.json` | Per-image `{image_id, filename, candidate_count, vlm_candidates[]}`. |
| `doclaynet_vlm_class_changes.json` | Applied VLM decisions keyed by image. |
| `doclaynet_vlm_errors.json` | Per-image refinement exceptions. |
| `overlays/*_boxes.png` | Detector predictions visualized. |
| `overlays_vlm_refinement/*_boxes.png` | Refined predictions visualized. |
| `vlm_inputs/images/*_annotated.png` | All boxes drawn; candidates labelled with id + class. |
| `vlm_inputs/prompts/*_prompt.txt` | System + user prompt for each VLM call. |

## Configuration wiring

`run_doclaynet_eval.py` merges config sections before calling refinement:

```yaml
layout.refinement   # enabled, thresholds, max_vlm_clusters, debug
vlm                 # enabled, provider, model, API keys
ocr                 # lang, min_confidence (VLM OCR context)
layout.detector     # weights, conf/iou thresholds, device
```

Key refinement knobs:

| Key | Default | Effect |
|-----|---------|--------|
| `containment_threshold` | 0.75 | Same-class nested box removal. |
| `vlm_cluster_iou_threshold` | 0.35 | Overlap threshold for VLM candidacy and remove gating. |
| `vlm_low_confidence_threshold` | 0.45 | Flag low-confidence boxes for VLM review. |
| `max_vlm_clusters` | 1 | Max VLM API calls per page batch per eval image. |

## VLM input image convention

VLM annotated pages show **every** predicted box as a light gray rectangle. **Only candidates** receive a colored box and label (`b{id} {ClassName}`) with no confidence score on the image. Prompts and `doclaynet_vlm_candidates.json` carry the structured metadata.

## Validation pattern

Prefer contract tests over full model regression:

- YOLO labels map to expected DocLayNet category ids.
- `val.txt` entries resolve to existing images with non-empty labels.
- Prediction JSON uses COCO `bbox=[x, y, w, h]`.
- COCO GT has annotations before mAP is computed.
- `candidate_count` in `doclaynet_vlm_candidates.json` equals `len(vlm_candidates)`.
- Report clearing (`GENERATED_REPORTS` in `run_doclaynet_eval.py`) only removes known generated artifacts.

## Extension rules

1. Add reusable detection logic under `src/layout_pdf_rag/`, not in scripts.
2. Keep CLI scripts as argument parsers + config loaders + single core calls.
3. Write new eval outputs under `reports/doclaynet/` and document the contract here.
4. Keep large downloads explicit (`download_*.py`); do not download weights on import.
5. VLM decisions must respect `ALLOWED_VLM_CLASS_FLIPS` and overlap-gated removals.
6. New candidate fields belong in `_candidate_payload()` and should appear in both prompts and `doclaynet_vlm_candidates.json`.
