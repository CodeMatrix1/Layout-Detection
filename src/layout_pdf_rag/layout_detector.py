"""DocLayout-YOLO pretrained layout detection (Path A)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .doclaynet.constants import DOCLAYOUT_TO_DOCLAYNET, DOCLAYNET_YOLO_ID_TO_NAME
from .models import BBox


@dataclass
class DetectedRegion:
    """Layout region from DocLayout-YOLO."""

    page_index: int
    class_name: str
    class_id: int
    bbox: BBox
    confidence: float


class LayoutDetector:
    """Lazy-loaded DocLayout-YOLO model for page layout detection."""

    DEFAULT_HF_REPO = "juliozhao/DocLayout-YOLO-DocStructBench"
    DEFAULT_WEIGHTS = "doclayout_yolo_docstructbench_imgsz1024.pt"
    HF_REPO_WEIGHTS = {
        "juliozhao/DocLayout-YOLO-DocStructBench": DEFAULT_WEIGHTS,
        "juliozhao/DocLayout-YOLO-DocLayNet-Docsynth300K_pretrained": (
            "doclayout_yolo_doclaynet_imgsz1120_docsynth_pretrain.pt"
        ),
    }

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 1024,
        device: str = "cpu",
        hf_repo: str | None = None,
        hf_filename: str | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.device = device
        self.iou_threshold = iou_threshold
        self.hf_repo = hf_repo or self.DEFAULT_HF_REPO
        self.hf_filename = hf_filename
        self._model = None

    @property
    def is_doclaynet_model(self) -> bool:
        repo = self.hf_repo.lower()
        filename = self._weights_filename().lower()
        model_path = str(self.model_path or "").lower()
        return (
            "doclaynet" in repo
            or "doclaynet" in filename
            or "doclaynet" in model_path
        )

    def _weights_filename(self) -> str:
        return self.hf_filename or self.HF_REPO_WEIGHTS.get(
            self.hf_repo, self.DEFAULT_WEIGHTS
        )

    def _resolve_weights(self) -> str:
        if self.model_path and self.model_path.exists():
            return str(self.model_path)
        try:
            from huggingface_hub import hf_hub_download

            return hf_hub_download(
                repo_id=self.hf_repo,
                filename=self._weights_filename(),
            )
        except Exception as exc:
            raise FileNotFoundError(
                "DocLayout-YOLO weights not found. Run:\n"
                "  python scripts/download_model_weights.py "
                f"--repo {self.hf_repo} --filename {self._weights_filename()}\n"
                f"Original error: {exc}"
            ) from exc

    def _get_model(self):
        if self._model is None:
            from doclayout_yolo import YOLOv10

            if self.model_path and Path(self.model_path).exists():
                self._model = YOLOv10(str(self.model_path))
            else:
                try:
                    self._model = YOLOv10.from_pretrained(self.hf_repo)
                except Exception:
                    weights = self._resolve_weights()
                    self._model = YOLOv10(weights)
        return self._model

    def detect_page(
        self,
        image_bgr: np.ndarray,
        page_index: int = 0,
    ) -> list[DetectedRegion]:
        """Run layout detection on a single page image (BGR, H×W×3)."""
        model = self._get_model()
        results = model.predict(
            image_bgr,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            iou=0.45,          # Prevent over-suppression of nested boxes
            half=True,         # FP16 for ~2x speed on modern GPUs
            augment=False,     # TTA adds latency; not needed for documents
            agnostic_nms=False # Keep class-aware NMS for layout classes
        )
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        regions: list[DetectedRegion] = []
        names = model.names
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            if self.is_doclaynet_model:
                class_name = DOCLAYNET_YOLO_ID_TO_NAME.get(cls_id, str(cls_id))
            else:
                class_name = names.get(cls_id, str(cls_id))
            regions.append(
                DetectedRegion(
                    page_index=page_index,
                    class_name=class_name,
                    class_id=cls_id,
                    bbox=BBox(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                    confidence=conf,
                )
            )
        return regions

    def detect_document(self, pages: list[Any]) -> list[DetectedRegion]:
        """Detect on all PageImage objects from pdf_render."""
        all_regions: list[DetectedRegion] = []
        for page in pages:
            all_regions.extend(self.detect_page(page.image, page.page_index))
        return all_regions


def doclaynet_class_name(detector_class: str) -> str:
    """Map detector label to DocLayNet category name."""
    key = detector_class.lower().strip().replace("_", "-")
    return DOCLAYOUT_TO_DOCLAYNET.get(key, detector_class)
