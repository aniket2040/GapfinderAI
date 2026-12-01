"""OCR fallback for scanned (image-only) PDFs."""

import io

import pytest

from backend.infrastructure import ocr
from backend.infrastructure.text_extraction import (
    ExtractionErrorCode,
    PDFTextExtractor,
    TextExtractionError,
)

from tests.unit.test_text_extraction import make_pdf


def make_scanned_pdf(lines: list[str]) -> bytes:
    """Build a PDF whose only content is a picture of ``lines`` (no text layer)."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1240, 600), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=56)
    for index, line in enumerate(lines):
        draw.text((60, 60 + index * 120), line, fill="black", font=font)
    buf = io.BytesIO()
    image.save(buf, "PDF", resolution=150.0)
    return buf.getvalue()


def test_scanned_pdf_is_read_with_ocr():
    pytest.importorskip("rapidocr_onnxruntime")
    pytest.importorskip("pypdfium2")

    text = PDFTextExtractor().extract_bytes(
        make_scanned_pdf(["Photosynthesis", "Cellular Respiration"])
    )

    assert "photosynthesis" in text.lower()
    assert "respiration" in text.lower()


def test_scanned_pdf_without_ocr_still_reports_no_text(monkeypatch):
    monkeypatch.setattr(ocr, "ocr_available", lambda: False)

    with pytest.raises(TextExtractionError) as exc_info:
        PDFTextExtractor().extract_bytes(make_scanned_pdf(["Photosynthesis"]))

    assert exc_info.value.code == ExtractionErrorCode.NO_TEXT_CONTENT


def test_pdf_with_text_layer_does_not_run_ocr(monkeypatch):
    def fail(_data):
        raise AssertionError("OCR must not run when the PDF has a text layer")

    monkeypatch.setattr(ocr, "ocr_pdf_pages", fail)

    text = PDFTextExtractor().extract_bytes(make_pdf(["Cell Biology"]))

    assert "Cell Biology" in text
