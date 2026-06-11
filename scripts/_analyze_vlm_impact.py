#!/usr/bin/env python3
"""Compare detector-only vs VLM-refined DocLayNet metrics."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from layout_pdf_rag.doclaynet.evaluation import evaluate_predictions_coco

REPORT = ROOT / "reports" / "doclaynet"


def main() -> None:
    gt = json.loads((REPORT / "doclaynet_gt_coco.json").read_text(encoding="utf-8"))
    det = json.loads((REPORT / "doclaynet_detector_predictions.json").read_text(encoding="utf-8"))
    ref = json.loads((REPORT / "doclaynet_predictions.json").read_text(encoding="utf-8"))
    changes = json.loads((REPORT / "doclaynet_vlm_class_changes.json").read_text(encoding="utf-8"))
    cands = json.loads((REPORT / "doclaynet_vlm_candidates.json").read_text(encoding="utf-8"))
    confusion = json.loads((REPORT / "doclaynet_confusion.json").read_text(encoding="utf-8"))

    m_det = evaluate_predictions_coco(gt, det)
    m_ref = evaluate_predictions_coco(gt, ref)

    print("=== mAP ===")
    print(
        f"detector only: mAP={m_det['mAP_50_95_pct']:.2f}% "
        f"AP50={m_det['AP50_pct']:.2f}% preds={len(det)}"
    )
    print(
        f"after VLM:     mAP={m_ref['mAP_50_95_pct']:.2f}% "
        f"AP50={m_ref['AP50_pct']:.2f}% preds={len(ref)}"
    )
    print(f"delta mAP: {m_ref['mAP_50_95_pct'] - m_det['mAP_50_95_pct']:+.3f} pts")

    mods = rem = 0
    flip_counter: Counter[tuple[str, str]] = Counter()
    for lst in changes.values():
        for c in lst:
            if c["action"] == "modify":
                mods += 1
                flip_counter[(c["from_class"], c["to_class"])] += 1
            else:
                rem += 1

    print("\n=== VLM actions ===")
    print(f"modify={mods} remove={rem} images touched={sum(1 for v in changes.values() if v)}")
    for (src, dst), n in flip_counter.most_common():
        print(f"  {src} -> {dst}: {n}")

    zero_cand = sum(1 for v in cands.values() if v.get("candidate_count", 0) == 0)
    total_cand = sum(v.get("candidate_count", 0) for v in cands.values())
    print(f"\n=== candidate coverage ===")
    print(f"images with 0 candidates: {zero_cand}/{len(cands)}")
    print(f"total vlm_candidates: {total_cand} (avg {total_cand/len(cands):.1f}/image)")

    print("\n=== top confusion (pred -> gt) still in refined run ===")
    mismatches = [
        row for row in confusion if row["predicted_category_id"] != row["matched_gt_category_id"]
    ]
    mismatches.sort(key=lambda r: r["count"], reverse=True)
    for row in mismatches[:12]:
        print(
            f"  {row['predicted_category']} -> {row['matched_gt_category']}: {row['count']}"
        )

    # How many confusion errors are in allowed flip direction?
    allowed = {
        ("Text", "Caption"),
        ("Text", "Page-footer"),
        ("Text", "Section-header"),
        ("Caption", "Text"),
        ("Caption", "Section-header"),
        ("Page-footer", "Text"),
        ("Page-header", "Text"),
        ("Section-header", "Text"),
        ("Section-header", "Page-header"),
        ("Section-header", "Caption"),
    }
    fixable = sum(
        row["count"]
        for row in mismatches
        if (row["predicted_category"], row["matched_gt_category"]) in allowed
    )
    total_mis = sum(row["count"] for row in mismatches)
    print(f"\nfixable by allowed flips (overlap in confusion): {fixable}/{total_mis} matched boxes")


if __name__ == "__main__":
    main()
