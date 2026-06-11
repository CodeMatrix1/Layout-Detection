"""DocLayNet / ICDAR 2023 layout detection label set (11 classes)."""

from __future__ import annotations

# Official DocLayNet category names (COCO category order used in competition)
DOCLAYNET_CATEGORIES: list[str] = [
    "Caption",
    "Footnote",
    "Formula",
    "List-item",
    "Page-footer",
    "Page-header",
    "Picture",
    "Section-header",
    "Table",
    "Text",
    "Title",
]

DOCLAYNET_CATEGORY_IDS: dict[str, int] = {
    name: idx + 1 for idx, name in enumerate(DOCLAYNET_CATEGORIES)
}

DOCLAYNET_CATEGORY_COLORS: dict[str, tuple[int, int, int]] = {
    # BGR colors for OpenCV drawing.
    "Caption": (64, 128, 255),
    "Footnote": (255, 128, 64),
    "Formula": (192, 64, 255),
    "List-item": (64, 192, 128),
    "Page-footer": (255, 192, 64),
    "Page-header": (64, 224, 255),
    "Picture": (255, 96, 160),
    "Section-header": (128, 224, 64),
    "Table": (224, 128, 255),
    "Text": (80, 220, 80),
    "Title": (80, 80, 240),
}

DOCLAYNET_YOLO_ID_TO_NAME: dict[int, str] = {
    idx: name for idx, name in enumerate(DOCLAYNET_CATEGORIES)
}

DOCLAYOUT_TO_DOCLAYNET: dict[str, str] = {
    "abandon": "abandon",
    "caption": "Caption",
    "equation": "Formula",
    "figure": "Picture",
    "footnote": "Footnote",
    "formula": "Formula",
    "header": "Section-header",
    "heading": "Section-header",
    "image": "Picture",
    "list": "List-item",
    "list item": "List-item",
    "list-item": "List-item",
    "page footer": "Page-footer",
    "page header": "Page-header",
    "page-footer": "Page-footer",
    "page-header": "Page-header",
    "paragraph": "Text",
    "picture": "Picture",
    "plain text": "Text",
    "section header": "Section-header",
    "section-header": "Section-header",
    "table": "Table",
    "text": "Text",
    "title": "Title",
}

# DocLayout-YOLO DocLayNet-finetuned checkpoint reports ~79.7 mAP (Docsynth pretrained)
LEADERBOARD_REFERENCE: dict[str, float] = {
    "DocLayout-YOLO (DocSynth pretrain, DocLayNet)": 79.7,
    "DocLayout-YOLO (from scratch, DocLayNet)": 77.7,
    "AP50 DocLayout-YOLO (DocSynth pretrain)": 93.4,
    "AP50 DocLayout-YOLO (from scratch)": 93.0,
}
