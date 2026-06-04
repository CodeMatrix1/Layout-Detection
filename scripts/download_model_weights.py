#!/usr/bin/env python3
"""Download DocLayout-YOLO pretrained weights."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "weights"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help="Directory to store weights",
    )
    parser.add_argument(
        "--repo",
        default="juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained",
    )
    parser.add_argument(
        "--filename",
        default="doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt",
    )
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    args.output.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id=args.repo,
        filename=args.filename,
        local_dir=str(args.output),
    )
    print(f"Downloaded: {path}")
    print("Set config layout.detector.model_path to this file, or use HF from_pretrained.")


if __name__ == "__main__":
    main()
