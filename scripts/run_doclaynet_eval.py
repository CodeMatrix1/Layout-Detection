#!/usr/bin/env python3
"""
Evaluate DocLayout-YOLO on DocLayNet val split.
Computes COCO mAP @ IoU 0.50:0.95 and AP50 (ICDAR leaderboard metrics).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Load .env file if it exists
env_file = ROOT / ".env"
if env_file.exists():
    with env_file.open() as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                key = key.strip().replace("set ", "")
                value = value.strip()
                os.environ.setdefault(key, value)

from layout_pdf_rag.config import load_config
from layout_pdf_rag.doclaynet.evaluation import run_doclaynet_detection_eval
from layout_pdf_rag.layout_detector import LayoutDetector


GENERATED_REPORTS = [
    "doclaynet_predictions.json",
    "doclaynet_detector_predictions.json",
    "doclaynet_vlm_class_changes.json",
    "doclaynet_vlm_candidates.json",
    "doclaynet_vlm_errors.json",
    "doclaynet_gt_coco.json",
    "doclaynet_metrics.json",
    "doclaynet_confusion.json",
    "DOCLAYNET_LEADERBOARD.md",
    "overlays",
    "overlays_vlm_refinement",
    "vlm_inputs",
]


def clear_previous_outputs(output_dir: Path) -> int:
    """Remove generated DocLayNet report files before a fresh run."""
    import os
    import stat
    
    def handle_remove_readonly(func, path, exc):
        """Error handler for Windows file deletion (handle read-only files)."""
        if not os.access(path, os.W_OK):
            os.chmod(path, stat.S_IWUSR | stat.S_IREAD)
            func(path)
        else:
            raise exc[1]

    def clear_dir_contents(path: Path) -> bool:
        """Clear generated files inside a directory without deleting the directory."""
        removed_any = False
        for child in path.iterdir():
            try:
                if child.is_dir():
                    shutil.rmtree(child, onerror=handle_remove_readonly)
                else:
                    child.unlink(missing_ok=True)
                removed_any = True
            except PermissionError:
                print(f"Warning: could not clear locked artifact: {child}")
        return removed_any
    
    removed = 0
    for name in GENERATED_REPORTS:
        path = output_dir / name
        if path.is_dir():
            if clear_dir_contents(path):
                removed += 1
        elif path.exists():
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except PermissionError:
                print(f"Warning: could not clear locked artifact: {path}")
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description="DocLayNet layout detection eval")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "doclaynet",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "doclaynet",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=50,
        help="Limit images for faster local eval (use 0 for all)",
    )
    parser.add_argument("--device", default=None, help="cpu or cuda:0")
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Keep previous generated report files before running",
    )
    parser.add_argument(
        "--no-print-boxes",
        action="store_true",
        help="Do not print per-image ground-truth and predicted box boundaries",
    )
    parser.add_argument(
        "--no-overlays",
        action="store_true",
        help="Do not save per-image bbox overlay PNGs",
    )
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Data not found: {args.data_dir}")
        print("Run: python scripts/download_doclaynet.py")
        sys.exit(1)

    cfg = load_config(args.config)
    det_cfg = cfg.get("layout", {}).get("detector", {})
    device = args.device or det_cfg.get("device", "cpu")
    max_samples = args.max_samples if args.max_samples > 0 else None

    detector = LayoutDetector(
        model_path=det_cfg.get("model_path"),
        conf_threshold=det_cfg.get("conf_threshold", 0.25),
        iou_threshold=det_cfg.get("iou_threshold", 0.45),
        imgsz=det_cfg.get("imgsz", 1024),
        device=device,
        hf_repo=det_cfg.get("hf_repo"),
        hf_filename=det_cfg.get("hf_filename"),
    )

    print(f"Evaluating on {args.data_dir} ({args.split}, max={max_samples}) ...")
    if not args.no_clear:
        removed = clear_previous_outputs(args.output)
        if removed:
            print(f"Cleared {removed} previous report artifact(s).")
    refinement_cfg = cfg.get("layout", {}).get("refinement", {})
    refinement_cfg["vlm"] = cfg.get("vlm", {})
    refinement_cfg["ocr"] = cfg.get("ocr", {})
    result = run_doclaynet_detection_eval(
        data_root=args.data_dir,
        detector=detector,
        split=args.split,
        max_samples=max_samples,
        output_dir=args.output,
        print_boundaries=not args.no_print_boxes,
        save_overlays=not args.no_overlays,
        refinement_config=refinement_cfg,
    )

    summary = result["summary"]
    print("\n=== DocLayNet detection metrics (leaderboard) ===")
    print(f"  mAP @ IoU 0.50:0.95: {summary['mAP_50_95_pct']:.2f}%")
    print(f"  AP50:                {summary['AP50_pct']:.2f}%")
    print(f"  Images evaluated:    {summary['num_images']}")
    print(f"\nWrote reports to {args.output}")
    print("  - doclaynet_metrics.json")
    print("  - doclaynet_confusion.json")
    print("  - doclaynet_vlm_class_changes.json")
    print("  - doclaynet_vlm_candidates.json")
    print("  - vlm_inputs/images/*_annotated.png")
    print("  - vlm_inputs/prompts/*_prompt.txt")
    if result.get("vlm_errors"):
        print(f"  - doclaynet_vlm_errors.json ({len(result['vlm_errors'])} image(s))")
    else:
        print("  - doclaynet_vlm_errors.json")
    print("  - DOCLAYNET_LEADERBOARD.md")
    if not args.no_overlays:
        print("  - overlays/*_boxes.png")
        print("  - overlays_vlm_refinement/*_boxes.png")


if __name__ == "__main__":
    main()
