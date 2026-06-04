"""Shared data models for the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class BlockType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    OTHER = "other"


@dataclass
class BBox:
    """Axis-aligned bounding box in page coordinates (x0, y0, x1, y1)."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2

    def union(self, other: BBox) -> BBox:
        return BBox(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )

    def to_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]

    @classmethod
    def from_quad(cls, quad: list[list[float]]) -> BBox:
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        return cls(min(xs), min(ys), max(xs), max(ys))


@dataclass
class OCRLine:
    page_index: int
    text: str
    bbox: BBox
    confidence: float
    line_height: float = 0.0


@dataclass
class LayoutBlock:
    page_index: int
    block_type: BlockType
    text: str
    bbox: BBox
    line_indices: list[int] = field(default_factory=list)
    reading_order: int = 0


@dataclass
class Chunk:
    chunk_id: str
    text: str
    method: str
    page_index: int | None = None
    bbox: BBox | None = None
    block_type: BlockType | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PageImage:
    page_index: int
    image: Any  # numpy ndarray (BGR)
    width: int
    height: int
    dpi: int
