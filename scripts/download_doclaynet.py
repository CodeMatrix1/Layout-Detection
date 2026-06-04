#!/usr/bin/env python3
"""Download DocLayNet benchmark data for layout detection eval."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_OUT = ROOT / "data" / "doclaynet"


def download_yolo_full_tar(local_dir: Path) -> None:
    """Full YOLO tarball (~30 GB). Requires sufficient disk space."""
    from huggingface_hub import hf_hub_download
    import tarfile

    print("Downloading doclaynet.tar.gz (~30 GB) from juliozhao/doclayout-yolo-DocLayNet ...")
    archive = hf_hub_download(
        repo_id="juliozhao/doclayout-yolo-DocLayNet",
        repo_type="dataset",
        filename="doclaynet.tar.gz",
        local_dir=str(local_dir),
    )
    print(f"Extracting {archive} ...")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=local_dir)
    print(f"Done: {local_dir}")


def download_hf_subset(
    output_dir: Path, split: str, max_samples: int, cache_dir: Path | None
) -> None:
    from layout_pdf_rag.doclaynet.materialize import materialize_hf_subset_to_yolo

    print(
        f"Streaming DocLayNet-v1.2 split={split} "
        f"(max {max_samples} pages) -> {output_dir}"
    )
    n = materialize_hf_subset_to_yolo(
        output_dir,
        split=split,
        max_samples=max_samples,
        cache_dir=cache_dir,
    )
    print(f"Materialized {n} pages with labels.")


def download_icdar_dev(output_dir: Path) -> None:
    from layout_pdf_rag.doclaynet.materialize import materialize_icdar_dev_to_yolo

    print(f"Downloading ICDAR 2023 DocLayNet dev set (~8 MB) -> {output_dir}")
    n = materialize_icdar_dev_to_yolo(output_dir)
    print(f"Materialized {n} pages (images only — not valid for mAP).")


def download_competition_gt(output_dir: Path, max_samples: int) -> None:
    from layout_pdf_rag.doclaynet.materialize import materialize_competition_with_gt

    materialize_competition_with_gt(output_dir, max_samples=max_samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DocLayNet benchmark data")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT,
    )
    parser.add_argument(
        "--mode",
        choices=["subset", "icdar-dev", "competition-gt", "full"],
        default="competition-gt",
        help="competition-gt=labeled ICDAR set (~400MB); icdar-dev=images only; subset=HF",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="HF cache dir (default: data/doclaynet/hf_cache on project drive)",
    )
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200,
        help="Pages to download in subset mode",
    )
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    cache = args.cache_dir or (args.output / "hf_cache")

    if args.mode == "full":
        download_yolo_full_tar(args.output)
    elif args.mode == "icdar-dev":
        download_icdar_dev(args.output)
    elif args.mode == "competition-gt":
        download_competition_gt(args.output, args.max_samples)
    else:
        download_hf_subset(args.output, args.split, args.max_samples, cache)

    print("\nNext steps:")
    print("  python scripts/download_model_weights.py")
    print(f"  python scripts/run_doclaynet_eval.py --data-dir {args.output}")


if __name__ == "__main__":
    main()
