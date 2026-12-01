"""Optional OCR fallback for PDFs that have no text layer (scanned documents).

``ocr_pdf_pages`` renders each PDF page to an image with ``pypdfium2`` and
recognises the text with RapidOCR (ONNX runtime, no system binaries needed).
Both libraries are imported lazily so the backend runs without them; when they
are missing ``ocr_available`` is False and callers keep their text-only
behaviour.

The OCR engine loads its models on first use and is shared afterwards.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: Pages beyond this count are not OCR'd (bounds processing time per upload).
MAX_OCR_PAGES = 100
#: Render scale relative to 72 dpi; 2.0 (about 144 dpi) is a speed/accuracy balance.
RENDER_SCALE = 2.0
#: Recognised lines below this confidence are dropped as noise.
MIN_CONFIDENCE = 0.5

_engine: Optional[Any] = None
_engine_lock = threading.Lock()


def ocr_available() -> bool:
    """True if the OCR dependencies can be imported."""
    try:
        import pypdfium2  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _get_engine() -> Any:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from rapidocr_onnxruntime import RapidOCR

                _engine = RapidOCR()
    return _engine


def _page_text(engine: Any, image: Any) -> str:
    """Recognise one page image (numpy array) and return its lines of text."""
    result, _ = engine(image)
    if not result:
        return ""
    lines = []
    for item in result:
        # Each item is [box, text, confidence]; RapidOCR returns confidence
        # as a float or a numeric string depending on the version.
        text, confidence = item[1], float(item[2])
        if text and text.strip() and confidence >= MIN_CONFIDENCE:
            lines.append(text.strip())
    return "\n".join(lines)


def ocr_pdf_pages(data: bytes) -> str:
    """OCR every page of a PDF given as bytes and return the joined text.

    Raises ``ImportError`` if the OCR libraries are not installed. Page text is
    separated by a blank line, like the text-layer extraction path.
    """
    import numpy as np
    import pypdfium2 as pdfium

    engine = _get_engine()
    pdf = pdfium.PdfDocument(data)
    try:
        total = len(pdf)
        if total > MAX_OCR_PAGES:
            logger.warning(
                "PDF has %d pages; OCR limited to the first %d",
                total,
                MAX_OCR_PAGES,
            )
        pages: list[str] = []
        for index in range(min(total, MAX_OCR_PAGES)):
            page = pdf[index]
            try:
                image = page.render(scale=RENDER_SCALE).to_pil().convert("RGB")
            finally:
                page.close()
            text = _page_text(engine, np.array(image))
            if text:
                pages.append(text)
        return "\n\n".join(pages)
    finally:
        pdf.close()
