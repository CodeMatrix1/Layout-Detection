"""OCR extraction with PaddleOCR."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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

        if not result:
            return lines

        for item in _iter_ocr_items(result):
            parsed = _parse_ocr_item(item)
            if parsed is None:
                continue
            quad, text, confidence = parsed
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


def _iter_ocr_items(result: Any) -> list[Any]:
    """Normalize PaddleOCR 2.x/3.x result containers into row-like items."""
    if isinstance(result, dict):
        return _items_from_paddleocr_dict(result)

    if not isinstance(result, list):
        return []

    items: list[Any] = []
    for page_result in result:
        if page_result is None:
            continue
        if isinstance(page_result, dict):
            items.extend(_items_from_paddleocr_dict(page_result))
            continue
        if _looks_like_ocr_item(page_result):
            items.append(page_result)
            continue
        if isinstance(page_result, list):
            items.extend(page_result)
    return items


def _items_from_paddleocr_dict(page_result: dict[str, Any]) -> list[Any]:
    polys = _first_present(page_result, "rec_polys", "dt_polys", "rec_boxes", "boxes")
    texts = _first_present(page_result, "rec_texts", "texts")
    scores = _first_present(page_result, "rec_scores", "scores")
    if polys is None or texts is None or scores is None:
        return []
    return [[poly, (text, score)] for poly, text, score in zip(polys, texts, scores)]


def _first_present(values: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in values and values[key] is not None:
            return values[key]
    return None


def _looks_like_ocr_item(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return False
    return _looks_like_quad(value[0])


def _looks_like_quad(value: Any) -> bool:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 4:
        return False
    return all(isinstance(point, (list, tuple, np.ndarray)) and len(point) >= 2 for point in value)


def _parse_ocr_item(item: Any) -> tuple[list[list[float]], str, float] | None:
    if not _looks_like_ocr_item(item):
        return None

    quad = item[0]
    text_conf = item[1]
    if isinstance(text_conf, dict):
        text = text_conf.get("text") or text_conf.get("rec_text") or text_conf.get("label")
        confidence = text_conf.get("confidence", text_conf.get("score", text_conf.get("rec_score")))
    elif isinstance(text_conf, (list, tuple)) and len(text_conf) >= 2:
        text, confidence = text_conf[0], text_conf[1]
    else:
        return None

    try:
        confidence_float = float(confidence)
    except (TypeError, ValueError):
        return None

    return _quad_to_list(quad), str(text), confidence_float


def _quad_to_list(quad: Any) -> list[list[float]]:
    return [[float(point[0]), float(point[1])] for point in quad]
