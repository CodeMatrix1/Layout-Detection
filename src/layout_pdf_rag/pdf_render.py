"""Render PDF pages to images using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import fitz
import numpy as np

from .models import PageImage


def render_pdf(pdf_path: Path | str, dpi: int = 150) -> list[PageImage]:
    """Render each PDF page to a BGR numpy image."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    doc = fitz.open(path)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pages: list[PageImage] = []

    try:
        for page_index in range(len(doc)):
            page = doc[page_index]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            # PyMuPDF returns RGB; OpenCV / PaddleOCR expect BGR
            rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            bgr = rgb[:, :, ::-1].copy()
            pages.append(
                PageImage(
                    page_index=page_index,
                    image=bgr,
                    width=pix.width,
                    height=pix.height,
                    dpi=dpi,
                )
            )
    finally:
        doc.close()

    return pages
