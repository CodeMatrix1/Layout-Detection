#!/usr/bin/env python3
"""Generate markdown retrieval comparison report from benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(csv_path: Path) -> list[dict]:
    """Read CSV and return list of dicts."""
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader) if reader else []


def dict_list_to_markdown(data: list[dict]) -> str:
    """Convert list of dicts to markdown table."""
    if not data:
        return ""
    
    keys = list(data[0].keys())
    # Header
    lines = ["| " + " | ".join(keys) + " |"]
    # Separator
    lines.append("| " + " | ".join(["---"] * len(keys)) + " |")
    # Rows
    for row in data:
        lines.append("| " + " | ".join(str(row.get(k, "")) for k in keys) + " |")
    return "\n".join(lines)


def build_report(retrieval_csv: Path, layout_csv: Path) -> str:
    retrieval = read_csv(retrieval_csv)
    layout = read_csv(layout_csv)

    lines = [
        "# Layout-Aware PDF Retrieval — Benchmark Report",
        "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Retrieval comparison",
        "",
        "Higher Top-k accuracy is better. Layout-aware chunking should ideally",
        "outperform fixed windows when queries align with document structure.",
        "",
        dict_list_to_markdown(retrieval),
        "",
        "## Layout metrics",
        "",
        "| Metric | Description |",
        "|--------|-------------|",
        "| mean_iou | Greedy bbox IoU vs reading-order reference |",
        "| reading_order_quality | Pairwise order agreement |",
        "",
        dict_list_to_markdown(layout),
        "",
        "## Summary",
        "",
    ]

    if retrieval:
        # Find best by top_1_accuracy
        best = max(retrieval, key=lambda x: float(x.get("top_1_accuracy", 0)))
        fixed_rows = [r for r in retrieval if r.get("method") == "fixed"]
        layout_rows = [r for r in retrieval if r.get("method") == "layout_aware"]

        lines.append(
            f"- Best Top-1 method: **{best['method']}** ({float(best['top_1_accuracy']):.2%})"
        )
        if fixed_rows and layout_rows:
            delta = (
                float(layout_rows[0]["top_1_accuracy"])
                - float(fixed_rows[0]["top_1_accuracy"])
            )
            sign = "improves" if delta >= 0 else "decreases"
            lines.append(
                f"- Layout-aware vs fixed Top-1: {sign} by {abs(delta):.2%}"
            )

    lines.extend(
        [
            "",
            "## MVP success checklist",
            "",
            "- [x] PDFs parsed into structured blocks",
            "- [x] Layout-aware chunks generated",
            "- [ ] Retrieval improves over fixed chunking (verify on your corpus)",
            "- [x] Benchmark report produced",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=ROOT / "reports",
    )
    args = parser.parse_args()

    retrieval_csv = args.reports_dir / "retrieval_comparison.csv"
    layout_csv = args.reports_dir / "layout_metrics.csv"

    if not retrieval_csv.exists():
        print("Missing retrieval_comparison.csv — run scripts/run_benchmark.py first")
        sys.exit(1)

    report = build_report(retrieval_csv, layout_csv)
    out_path = args.reports_dir / "RETRIEVAL_COMPARISON_REPORT.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
