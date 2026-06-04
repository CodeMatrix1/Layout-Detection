# Layout-Aware PDF Retrieval MVP

Lightweight document intelligence pipeline that parses PDFs, extracts OCR text with coordinates, infers simple layout structure, generates chunks (fixed / sentence / layout-aware), embeds them with sentence-transformers, retrieves via FAISS, and benchmarks retrieval quality.

## Scope (MVP)

| In scope | Out of scope |
|----------|----------------|
| PDF parsing | VLM extraction |
| PaddleOCR | LiteLLM, agents |
| DocLayout-YOLO (pretrained) + heuristics fallback | DOCX/PPTX, Streamlit |
| DocLayNet mAP evaluation | MLflow, cloud deploy |
| 3 chunking strategies | Detector training (DocSynth) |
| FAISS retrieval | VLM extraction |

## Stack

Python · PyMuPDF · PaddleOCR · DocLayout-YOLO · OpenCV · sentence-transformers · FAISS · pycocotools

## Pipeline

```
PDF → Render pages → OCR ─┐
                          ├→ Layout blocks (YOLO or heuristics) → Chunking
     Page images → YOLO ─┘
  → Embeddings → FAISS retrieval → Benchmark
```

## Layout detection (Path A)

**DocLayout-YOLO** (`layout.backend: yolo` in `config/default.yaml`) detects regions; OCR lines are assigned by bbox IoU.

```bash
pip install doclayout-yolo huggingface_hub pycocotools
python scripts/download_model_weights.py
```

Set `layout.backend: heuristic` to use geometry-only layout (no torch).

## DocLayNet benchmark & leaderboard metrics

Downloads YOLO-format [doclayout-yolo-DocLayNet](https://huggingface.co/datasets/juliozhao/doclayout-yolo-DocLayNet) and evaluates **COCO mAP @ IoU 0.50:0.95** and **AP50** (same as [ICDAR 2023 DocLayNet](https://ds4sd.github.io/icdar23-doclaynet/task/)).

```bash
# Download val/train images + labels (~several GB)
python scripts/download_doclaynet.py

# Run detection eval (adjust --max-samples; use --device cuda:0 if available)
python scripts/run_doclaynet_eval.py --data-dir data/doclaynet --max-samples 50
```

Outputs in `reports/doclaynet/`:

| File | Content |
|------|---------|
| `doclaynet_metrics.json` | mAP, AP50, per-class AP |
| `DOCLAYNET_LEADERBOARD.md` | Your scores vs DocLayout-YOLO paper references |
| `doclaynet_predictions.json` | COCO-format detections |

**Reference scores** (DocLayout-YOLO on DocLayNet, from paper): mAP **79.7%**, AP50 **93.4%** (Docsynth-pretrained). Use `juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained` weights in config for closer comparison.

Windows: if `pycocotools` fails, try `pip install pycocotools-windows`.

## Project layout

```
RAG-project/
├── ARCHITECTURE.md          # component boundaries and artifact contracts
├── config/default.yaml
├── data/
│   ├── pdfs/                 # input PDFs
│   └── benchmark/queries.json
├── scripts/
│   ├── create_sample_data.py
│   ├── run_pipeline.py
│   ├── run_benchmark.py
│   ├── generate_report.py
│   ├── download_doclaynet.py
│   ├── download_model_weights.py
│   └── run_doclaynet_eval.py
├── src/layout_pdf_rag/       # core package
├── reports/                  # CSV + markdown report
└── outputs/                  # pipeline JSON, optional overlays
```

See `ARCHITECTURE.md` for the production-pipeline structure, inspired by
`CyberRik/pokemon`: core modules in `src/`, thin command adapters in `scripts/`,
stable generated artifacts in `outputs/` and `reports/`, and contract-focused
validation.

## Setup

```bash
cd RAG-project
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install tabulate          # for markdown tables in reports
```

**Note:** PaddleOCR + PaddlePaddle are large. On first run, models download automatically. GPU is optional (`faiss-cpu` is used by default).

## Quick start

```bash
# 1. Sample PDFs + benchmark queries
python scripts/create_sample_data.py

# 2. Process PDFs (optional bbox overlays)
python scripts/run_pipeline.py data/pdfs/*.pdf --viz

# 3. Run benchmark
python scripts/run_benchmark.py

# 4. Markdown comparison report
python scripts/generate_report.py
```

Outputs:

- `reports/retrieval_comparison.csv` — Top-1 / Top-3 by chunking method
- `reports/layout_metrics.csv` — mean IoU, reading-order quality
- `reports/RETRIEVAL_COMPARISON_REPORT.md` — human-readable summary

## Chunking methods

| Method | Description |
|--------|-------------|
| `fixed` | Character windows with overlap |
| `sentence` | Sentence groups up to max length |
| `layout_aware` | Blocks from heading/paragraph heuristics; merge adjacent paragraphs |

## Layout heuristics

- **Headings:** taller line height vs page median
- **Paragraphs:** vertical gap + horizontal alignment
- **Reading order:** sort by page, y, then x

## Benchmarking

**Retrieval:** Top-1 and Top-3 accuracy against `data/benchmark/queries.json` (chunk IDs or text substrings).

**Layout:** greedy bbox IoU and reading-order agreement vs a reference ordering.

### DocLayNet / custom PDFs

1. Place PDFs in `data/pdfs/`
2. Add queries to `data/benchmark/queries.json` with `relevant_chunk_ids` or `relevant_text_substrings`
3. Re-run `run_benchmark.py` and `generate_report.py`

## Success criteria

- [x] PDFs → structured blocks
- [x] Layout-aware chunks generated
- [ ] Retrieval improves over fixed chunking (validate on your corpus)
- [x] Benchmark report produced

## License

MIT (add your own license if needed)
