# Architecture

This project follows a production-pipeline shape inspired by
`CyberRik/pokemon`: keep domain logic in importable modules, keep command-line
scripts thin, make evaluation/report outputs explicit, and validate contracts
with small focused tests.

## System Spine

```
inputs
  PDFs / DocLayNet images / benchmark queries
    |
    v
core package: src/layout_pdf_rag/
  render -> OCR -> layout detection -> layout blocks -> chunks -> embeddings
    |
    v
entry points: scripts/
  run_pipeline.py
  run_benchmark.py
  run_doclaynet_eval.py
    |
    v
artifacts
  outputs/  pipeline JSON and optional PDF overlays
  reports/  metrics, predictions, leaderboards, image bbox overlays
```

## Core Modules

`src/layout_pdf_rag/` owns reusable behavior. Code here should be importable,
testable, and free of command-line parsing.

| Module | Responsibility |
|--------|----------------|
| `pdf_render.py` | Render PDF pages into page images. |
| `ocr.py` | Extract text lines and OCR bounding boxes. |
| `layout_detector.py` | Load DocLayout-YOLO and produce detected regions. |
| `layout.py` / `layout_yolo.py` | Convert OCR lines and detected regions into layout blocks. |
| `chunking.py` | Build fixed, sentence, and layout-aware chunks. |
| `embedding.py` / `retrieval.py` | Build and query vector indexes. |
| `doclaynet/` | Dataset materialization, COCO conversion, and mAP evaluation. |

## Command Adapters

`scripts/` should stay thin: parse arguments, load config, call core modules,
and print/save results. They should not contain model logic.

| Script | Role |
|--------|------|
| `download_model_weights.py` | Fetch the configured DocLayout-YOLO checkpoint. |
| `download_doclaynet.py` | Materialize a labeled DocLayNet subset locally. |
| `run_doclaynet_eval.py` | Run image detection eval, clear stale reports, print/save boxes. |
| `run_pipeline.py` | Run PDF processing and optional visualization. |
| `run_benchmark.py` | Compare retrieval/chunking behavior. |
| `generate_report.py` | Turn benchmark CSVs into markdown summaries. |

## Artifact Contracts

Outputs are part of the architecture. They should be stable and easy to inspect.

| Path | Contract |
|------|----------|
| `data/doclaynet/images/val/*.png` | Evaluation input images. |
| `data/doclaynet/labels/val/*.txt` | YOLO labels, 0-indexed classes, normalized `cx cy w h`. |
| `data/doclaynet/val.txt` | Relative image paths used by evaluation. |
| `reports/doclaynet/doclaynet_gt_coco.json` | COCO-format ground truth generated from local labels. |
| `reports/doclaynet/doclaynet_predictions.json` | COCO-format model detections. |
| `reports/doclaynet/doclaynet_metrics.json` | mAP/AP50 and per-class AP. |
| `reports/doclaynet/overlays/*_boxes.png` | Visual GT/prediction box overlays. |
| `outputs/*_pipeline.json` | Serialized PDF pipeline chunks and metadata. |

## Validation Pattern

Borrowing the referenced repo's QA style, validation should focus on contracts:

- Dataset labels convert to expected DocLayNet category ids.
- `val.txt` references existing images and non-empty labels.
- Prediction JSON uses COCO `bbox=[x, y, w, h]`.
- COCO ground truth contains non-zero annotations before mAP evaluation.
- Report-clearing only removes generated report artifacts.

Prefer small tests for these contracts over large end-to-end model tests. Model
tests are slower and depend on local hardware/package state.

## Extension Rules

1. Add new reusable behavior under `src/layout_pdf_rag/`.
2. Add new CLI flows under `scripts/` as adapters over core modules.
3. Add generated files under `outputs/` or `reports/`, not inside `src/`.
4. Keep checkpoint/data downloads explicit; do not hide large downloads inside imports.
5. When adding an evaluation output, document its file contract here.
