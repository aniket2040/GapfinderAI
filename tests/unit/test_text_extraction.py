"""Unit tests for text extraction strategies (Requirements 1.1, 1.2, 1.3)."""

import io

import docx
import pytest

from backend.infrastructure.text_extraction import (
    DocxTextExtractor,
    ExtractionErrorCode,
    PDFTextExtractor,
    PlainTextExtractor,
    TextExtractionError,
    extract_text,
    extract_text_from_bytes,
    get_text_extractor,
    normalize_text,
)


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of Helvetica text per page."""
    n = len(pages)
    font_id = 3 + 2 * n
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            "<< /Type /Pages /Kids ["
            + " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
            + f"] /Count {n} >>"
        ).encode(),
    ]
    for i, text in enumerate(pages):
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Contents {4 + 2 * i} 0 R "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>"
            ).encode()
        )
        objects.append(
            b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content)
        )
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (num, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def make_docx() -> bytes:
    document = docx.Document()
    document.add_heading("Unit 1: Algebra", level=1)
    document.add_paragraph("Linear equations")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Topic"
    table.cell(0, 1).text = "Weight"
    table.cell(1, 0).text = "Quadratics"
    table.cell(1, 1).text = "20%"
    document.add_paragraph("Unit 2: Geometry")
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


# --- PDF -------------------------------------------------------------------


def test_pdf_extracts_text_from_all_pages():
    text = PDFTextExtractor().extract_bytes(make_pdf(["Photosynthesis", "Respiration"]))
    assert "Photosynthesis" in text
    assert "Respiration" in text
    assert text.index("Photosynthesis") < text.index("Respiration")


def test_pdf_from_file_path(tmp_path):
    path = tmp_path / "notes.pdf"
    path.write_bytes(make_pdf(["Cell Biology"]))
    assert "Cell Biology" in PDFTextExtractor().extract(str(path))


def test_corrupted_pdf_raises_extraction_error():
    with pytest.raises(TextExtractionError) as exc_info:
        PDFTextExtractor().extract_bytes(b"%PDF-1.4\ngarbage\n%%EOF")
    assert exc_info.value.code in (
        ExtractionErrorCode.CORRUPTED_FILE,
        ExtractionErrorCode.NO_TEXT_CONTENT,
    )


def test_pdf_without_text_raises_no_text_content():
    with pytest.raises(TextExtractionError) as exc_info:
        PDFTextExtractor().extract_bytes(make_pdf([""]))
    assert exc_info.value.code == ExtractionErrorCode.NO_TEXT_CONTENT


def test_encrypted_pdf_raises_encrypted_file():
    from PyPDF2 import PdfReader, PdfWriter

    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(make_pdf(["Secret"]))).pages:
        writer.add_page(page)
    writer.encrypt("password")
    buf = io.BytesIO()
    writer.write(buf)

    with pytest.raises(TextExtractionError) as exc_info:
        PDFTextExtractor().extract_bytes(buf.getvalue())
    assert exc_info.value.code == ExtractionErrorCode.ENCRYPTED_FILE


# --- DOCX ------------------------------------------------------------------


def test_docx_extracts_paragraphs_and_tables_in_order():
    text = DocxTextExtractor().extract_bytes(make_docx())
    lines = text.splitlines()
    assert lines[0] == "Unit 1: Algebra"
    assert "Linear equations" in lines
    assert "Topic\tWeight" in lines
    assert "Quadratics\t20%" in lines
    assert lines[-1] == "Unit 2: Geometry"


def test_corrupted_docx_raises_corrupted_file():
    with pytest.raises(TextExtractionError) as exc_info:
        DocxTextExtractor().extract_bytes(b"PK\x03\x04not really a zip")
    assert exc_info.value.code == ExtractionErrorCode.CORRUPTED_FILE
    assert exc_info.value.__cause__ is not None


# --- Plain text ------------------------------------------------------------


def test_plain_text_decodes_utf8_and_strips_bom():
    data = "\ufeffChapter 1 – Énergie\r\nKinetic energy\r\n".encode("utf-8")
    assert PlainTextExtractor().extract_bytes(data) == (
        "Chapter 1 – Énergie\nKinetic energy"
    )


def test_plain_text_rejects_non_utf8():
    with pytest.raises(TextExtractionError) as exc_info:
        PlainTextExtractor().extract_bytes("café".encode("latin-1"))
    assert exc_info.value.code == ExtractionErrorCode.INVALID_ENCODING


def test_whitespace_only_text_raises_no_text_content():
    with pytest.raises(TextExtractionError) as exc_info:
        PlainTextExtractor().extract_bytes(b"  \n\t\n ")
    assert exc_info.value.code == ExtractionErrorCode.NO_TEXT_CONTENT


def test_stream_is_read_from_start():
    stream = io.BytesIO(b"Thermodynamics")
    stream.seek(5)
    assert PlainTextExtractor().extract_stream(stream) == "Thermodynamics"


def test_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(TextExtractionError) as exc_info:
        PlainTextExtractor().extract(str(tmp_path / "missing.txt"))
    assert exc_info.value.code == ExtractionErrorCode.FILE_NOT_FOUND


def test_normalize_text_collapses_blank_lines_and_trailing_spaces():
    assert normalize_text("a  \n\n\n\nb\t\r\nc") == "a\n\nb\nc"


# --- Registry --------------------------------------------------------------


@pytest.mark.parametrize(
    "filename,content_type,expected",
    [
        ("syllabus.pdf", None, PDFTextExtractor),
        ("NOTES.DOCX", None, DocxTextExtractor),
        ("paper.txt", "application/octet-stream", PlainTextExtractor),
        (None, "application/pdf", PDFTextExtractor),
        (None, "text/plain; charset=utf-8", PlainTextExtractor),
        (None, DocxTextExtractor.mime_type, DocxTextExtractor),
    ],
)
def test_registry_selects_extractor(filename, content_type, expected):
    assert isinstance(get_text_extractor(filename, content_type), expected)


@pytest.mark.parametrize(
    "filename,content_type",
    [("image.png", None), (None, "image/png"), (None, None)],
)
def test_registry_returns_none_for_unsupported(filename, content_type):
    assert get_text_extractor(filename, content_type) is None


def test_extract_text_from_bytes_unsupported_format_lists_formats():
    with pytest.raises(TextExtractionError) as exc_info:
        extract_text_from_bytes(b"data", filename="slides.pptx")
    assert exc_info.value.code == ExtractionErrorCode.UNSUPPORTED_FORMAT
    assert "DOCX, PDF, TXT" in exc_info.value.message


def test_extract_text_dispatches_by_extension(tmp_path):
    path = tmp_path / "notes.docx"
    path.write_bytes(make_docx())
    assert "Unit 2: Geometry" in extract_text(str(path))
    assert "Respiration" in extract_text_from_bytes(
        make_pdf(["Respiration"]), filename="paper.pdf"
    )
