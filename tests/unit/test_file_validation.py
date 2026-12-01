"""Unit tests for file validation strategies (Requirements 1.4, 1.5)."""

import io
import zipfile
from dataclasses import dataclass
from typing import BinaryIO, Optional

import pytest

from backend.infrastructure.file_validation import (
    DocxValidationStrategy,
    PDFValidationStrategy,
    TextValidationStrategy,
    ValidationErrorCode,
    get_validation_strategy,
    validate_upload,
)


@dataclass
class FakeUpload:
    file: BinaryIO
    filename: Optional[str]
    content_type: Optional[str] = None


def upload(data: bytes, filename: Optional[str], content_type: Optional[str] = None):
    return FakeUpload(io.BytesIO(data), filename, content_type)


PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


def make_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<w:document/>")
    return buf.getvalue()


def test_valid_pdf_accepted_and_stream_rewound():
    f = upload(PDF_BYTES, "notes.pdf", "application/pdf")
    result = validate_upload(f)
    assert result.is_valid
    assert result.file_size == len(PDF_BYTES)
    assert f.file.tell() == 0


def test_pdf_without_magic_bytes_rejected():
    result = validate_upload(upload(b"hello world %%EOF", "fake.pdf"))
    assert result.error_code == ValidationErrorCode.CONTENT_MISMATCH


def test_truncated_pdf_rejected():
    result = validate_upload(upload(b"%PDF-1.4\n1 0 obj", "cut.pdf"))
    assert result.error_code == ValidationErrorCode.MALFORMED_FILE


def test_valid_utf8_text_accepted():
    assert validate_upload(upload("Photosynthesis — notes ✓".encode(), "a.txt")).is_valid


def test_non_utf8_text_rejected():
    result = validate_upload(upload(b"caf\xe9 \xff\xfe", "a.txt"))
    assert result.error_code == ValidationErrorCode.INVALID_ENCODING


def test_binary_text_rejected():
    result = validate_upload(upload(b"abc\x00def", "a.txt"))
    assert result.error_code == ValidationErrorCode.CONTENT_MISMATCH


def test_valid_docx_accepted():
    assert validate_upload(upload(make_docx(), "essay.docx")).is_valid


def test_plain_zip_named_docx_rejected():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "x")
    result = validate_upload(upload(buf.getvalue(), "x.docx"))
    assert result.error_code == ValidationErrorCode.CONTENT_MISMATCH


def test_corrupt_docx_rejected():
    result = validate_upload(upload(b"PK\x03\x04garbage", "x.docx"))
    assert result.error_code == ValidationErrorCode.MALFORMED_FILE


def test_empty_file_rejected():
    assert validate_upload(upload(b"", "a.txt")).error_code == ValidationErrorCode.EMPTY_FILE


@pytest.mark.parametrize("filename", ["image.png", "script.exe", "doc.doc", None])
def test_unsupported_format_lists_supported_formats(filename):
    result = validate_upload(upload(b"data", filename, "image/png"))
    assert not result.is_valid
    assert result.error_code == ValidationErrorCode.UNSUPPORTED_FORMAT
    for fmt in ("PDF", "TXT", "DOCX"):
        assert fmt in result.error_message
    assert result.details["supported_formats"] == ["docx", "pdf", "txt"]


def test_file_over_limit_rejected():
    strategy = TextValidationStrategy(max_size_bytes=10)
    result = strategy.validate(upload(b"a" * 11, "a.txt"))
    assert result.error_code == ValidationErrorCode.FILE_TOO_LARGE
    assert strategy.validate(upload(b"a" * 10, "a.txt")).is_valid


def test_default_limit_uses_settings(monkeypatch):
    from backend.core.config import settings

    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)
    over = b"%PDF-" + b"a" * (1024 * 1024) + b"%%EOF"
    result = validate_upload(upload(over, "big.pdf"))
    assert result.error_code == ValidationErrorCode.FILE_TOO_LARGE
    assert "1 MB" in result.error_message


def test_default_max_is_50mb():
    assert PDFValidationStrategy().max_size_bytes == 50 * 1024 * 1024


def test_strategy_selection_by_extension_and_mime():
    assert isinstance(get_validation_strategy("A.PDF"), PDFValidationStrategy)
    assert isinstance(get_validation_strategy("a.txt"), TextValidationStrategy)
    assert isinstance(get_validation_strategy("a.docx"), DocxValidationStrategy)
    assert isinstance(get_validation_strategy(None, "application/pdf"), PDFValidationStrategy)
    assert isinstance(
        get_validation_strategy(None, "text/plain; charset=utf-8"), TextValidationStrategy
    )
    assert get_validation_strategy(None, "image/png") is None
