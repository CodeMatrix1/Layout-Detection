"""OCR extraction with PaddleOCR."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .models import BBox, OCRLine, PageImage

if TYPE_CHECKING:
    from paddleocr import PaddleOCR


class OCRExtractor:
    """Wrap PaddleOCR to return text, bounding boxes, and confidence."""

    def __init__(
        self,
        lang: str = "en",
        use_angle_cls: bool = True,
        min_confidence: float = 0.5,
    ) -> None:
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self.min_confidence = min_confidence
        self._engine: PaddleOCR | None = None

    def _get_engine(self) -> PaddleOCR:
        if self._engine is None:
            from paddleocr import PaddleOCR

            try:
                self._engine = PaddleOCR(
                    use_angle_cls=self.use_angle_cls,
                    lang=self.lang,
                    show_log=False,
                )
            except ValueError as exc:
                if "Unknown argument: show_log" not in str(exc):
                    raise
                self._engine = PaddleOCR(
                    use_angle_cls=self.use_angle_cls,
                    lang=self.lang,
                )
        return self._engine

    def extract_page(self, page: PageImage) -> list[OCRLine]:
        engine = self._get_engine()
        try:
            result = engine.ocr(page.image, cls=self.use_angle_cls)
        except TypeError as exc:
            if "unexpected keyword argument 'cls'" not in str(exc):
                raise
            result = engine.ocr(page.image)
        lines: list[OCRLine] = []

        if not result or result[0] is None:
            return lines

        for item in result[0]:
            quad, (text, confidence) = item
            if confidence < self.min_confidence or not str(text).strip():
                continue
            bbox = BBox.from_quad(quad)
            line_height = bbox.height
            lines.append(
                OCRLine(
                    page_index=page.page_index,
                    text=str(text).strip(),
                    bbox=bbox,
                    confidence=float(confidence),
                    line_height=line_height,
                )
            )
        return lines

    def extract_document(self, pages: list[PageImage]) -> list[OCRLine]:
        all_lines: list[OCRLine] = []
        for page in pages:
            all_lines.extend(self.extract_page(page))
        return all_lines


def median_line_height(lines: list[OCRLine]) -> float:
    heights = [ln.line_height for ln in lines if ln.line_height > 0]
    if not heights:
        return 12.0
    return float(np.median(heights))
