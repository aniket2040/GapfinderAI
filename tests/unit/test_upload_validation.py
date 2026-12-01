"""Upload validation tests (task 5.5, Requirements 1.4, 1.5).

Complements ``test_file_validation.py`` with boundary cases for size limits,
MIME/extension selection, magic-byte placement and malformed content, plus
checks that text extraction of malformed files only raises
``TextExtractionError``.
"""

import io
import zipfile
from dataclasses import dataclass
from typing import BinaryIO, Optional

import docx
import pytest

from backend.core.config import settings
from backend.infrastructure.file_validation import (
    DocxValidationStrategy,
    PDFValidationStrategy,
    TextValidationStrategy,
    ValidationErrorCode,
    get_validation_strategy,
    validate_upload,
)
from backend.infrastructure.text_extraction import (
    ExtractionErrorCode,
    TextExtractionError,
    extract_text_from_bytes,
)

MB = 1024 * 1024
DOCX_MIME = DocxValidationStrategy.mime_type
PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


@dataclass
class FakeUpload:
    file: BinaryIO
    filename: Optional[str]
    content_type: Optional[str] = None


def upload(data: bytes, filename: Optional[str], content_type: Optional[str] = None):
    return FakeUpload(io.BytesIO(data), filename, content_type)


def minimal_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<w:document/>")
    return buf.getvalue()


def real_docx(text: str = "Unit 1: Algebra") -> bytes:
    document = docx.Document()
    document.add_paragraph(text)
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def pdf_of_size(size: int) -> bytes:
    body = b"%PDF-1.4\n"
    tail = b"\n%%EOF\n"
    return body + b"a" * (size - len(body) - len(tail)) + tail


# --------------------------------------------------------------------- #
# File size validation (Req 1.5)
# --------------------------------------------------------------------- #
class TestFileSize:
    def test_file_exactly_at_50mb_is_accepted(self):
        result = validate_upload(upload(pdf_of_size(50 * MB), "big.pdf"))
        assert result.is_valid, result.error_message
        assert result.file_size == 50 * MB

    def test_file_one_byte_over_50mb_is_rejected_with_limit_in_message(self):
        result = validate_upload(upload(pdf_of_size(50 * MB + 1), "big.pdf"))
        assert result.error_code == ValidationErrorCode.FILE_TOO_LARGE
        assert result.file_size == 50 * MB + 1
        assert result.details["max_size_bytes"] == 50 * MB
        assert "50 MB" in result.error_message

    @pytest.mark.parametrize(
        "strategy,data",
        [
            (PDFValidationStrategy(max_size_bytes=8), b"not a pdf at all"),
            (TextValidationStrategy(max_size_bytes=8), b"\xff\xfe\x00binary!!"),
            (DocxValidationStrategy(max_size_bytes=8), b"garbage garbage"),
        ],
    )
    def test_size_is_checked_before_content(self, strategy, data):
        # Oversized files are reported as too large, not as malformed.
        result = strategy.validate(upload(data, "x"))
        assert result.error_code == ValidationErrorCode.FILE_TOO_LARGE

    def test_size_ignores_current_stream_position_and_rewinds(self):
        f = upload(b"a" * 20, "a.txt")
        f.file.seek(15)
        result = TextValidationStrategy(max_size_bytes=10).validate(f)
        assert result.error_code == ValidationErrorCode.FILE_TOO_LARGE
        assert result.file_size == 20
        assert f.file.tell() == 0

    def test_rejected_file_stream_is_rewound(self):
        f = upload(b"hello", "fake.pdf")
        assert not validate_upload(f).is_valid
        assert f.file.tell() == 0


# --------------------------------------------------------------------- #
# MIME type / extension validation (Req 1.4)
# --------------------------------------------------------------------- #
class TestMimeType:
    @pytest.mark.parametrize(
        "content_type,expected",
        [
            ("application/pdf", PDFValidationStrategy),
            ("application/x-pdf", PDFValidationStrategy),
            ("APPLICATION/PDF", PDFValidationStrategy),
            ("text/plain; charset=utf-8", TextValidationStrategy),
            (DOCX_MIME, DocxValidationStrategy),
        ],
    )
    def test_mime_type_selects_strategy_when_filename_has_no_extension(
        self, content_type, expected
    ):
        assert isinstance(get_validation_strategy("upload", content_type), expected)

    def test_extension_takes_precedence_over_declared_mime(self):
        # A browser-sent generic or wrong MIME type does not change the strategy.
        assert isinstance(
            get_validation_strategy("notes.pdf", "text/plain"), PDFValidationStrategy
        )
        assert isinstance(
            get_validation_strategy("notes.docx", "application/octet-stream"),
            DocxValidationStrategy,
        )

    def test_unsupported_extension_is_rejected_even_with_supported_mime(self):
        result = validate_upload(upload(PDF_BYTES, "notes.exe", "application/pdf"))
        assert result.error_code == ValidationErrorCode.UNSUPPORTED_FORMAT

    @pytest.mark.parametrize(
        "filename,content_type",
        [
            (None, None),
            ("", None),
            ("upload", "application/octet-stream"),
            ("upload", "image/jpeg"),
            ("archive.zip", "application/zip"),
        ],
    )
    def test_unknown_formats_get_message_listing_supported_formats(
        self, filename, content_type
    ):
        result = validate_upload(upload(b"data", filename, content_type))
        assert result.error_code == ValidationErrorCode.UNSUPPORTED_FORMAT
        assert result.error_message == (
            "Unsupported file format. Supported formats: DOCX, PDF, TXT."
        )

    def test_formats_removed_from_settings_are_rejected(self, monkeypatch):
        monkeypatch.setattr(settings, "ALLOWED_FILE_TYPES", ["pdf", "txt"])
        for f in (
            upload(minimal_docx(), "essay.docx"),
            upload(minimal_docx(), None, DOCX_MIME),
        ):
            result = validate_upload(f)
            assert result.error_code == ValidationErrorCode.UNSUPPORTED_FORMAT
            assert result.details["supported_formats"] == ["pdf", "txt"]
            assert "DOCX" not in result.error_message
        assert validate_upload(upload(PDF_BYTES, "a.pdf")).is_valid


# --------------------------------------------------------------------- #
# Magic byte verification
# --------------------------------------------------------------------- #
class TestMagicBytes:
    @pytest.mark.parametrize(
        "content",
        [
            b"\x89PNG\r\n\x1a\n" + b"\x00" * 32 + b"%%EOF",  # PNG renamed to .pdf
            b"MZ\x90\x00" + b"\x00" * 32 + b"%%EOF",  # Windows executable
            minimal_docx(),  # DOCX renamed to .pdf
        ],
    )
    def test_non_pdf_content_named_pdf_is_rejected(self, content):
        result = validate_upload(upload(content, "notes.pdf", "application/pdf"))
        assert result.error_code == ValidationErrorCode.CONTENT_MISMATCH

    @pytest.mark.parametrize(
        "content", [PDF_BYTES, b"plain words here", b"\x89PNG\r\n\x1a\n\x00\x00"]
    )
    def test_non_zip_content_named_docx_is_rejected(self, content):
        result = validate_upload(upload(content, "notes.docx", DOCX_MIME))
        assert result.error_code == ValidationErrorCode.CONTENT_MISMATCH

    def test_pdf_header_within_first_kilobyte_is_accepted(self):
        content = b"x" * (1024 - len(b"%PDF-")) + PDF_BYTES
        assert validate_upload(upload(content, "a.pdf")).is_valid

    def test_pdf_header_after_first_kilobyte_is_rejected(self):
        content = b"x" * 1024 + PDF_BYTES
        result = validate_upload(upload(content, "a.pdf"))
        assert result.error_code == ValidationErrorCode.CONTENT_MISMATCH

    def test_pdf_eof_marker_must_be_near_end_of_file(self):
        content = PDF_BYTES + b"x" * 4096
        result = validate_upload(upload(content, "a.pdf"))
        assert result.error_code == ValidationErrorCode.MALFORMED_FILE

    def test_magic_bytes_win_over_declared_mime(self):
        # Valid PDF bytes uploaded with a misleading text MIME type still pass
        # as PDF, and the canonical MIME type is reported.
        result = validate_upload(upload(PDF_BYTES, "a.pdf", "text/plain"))
        assert result.is_valid
        assert result.mime_type == "application/pdf"

    def test_utf8_bom_text_is_accepted(self):
        assert validate_upload(upload(b"\xef\xbb\xbfChapter 1", "a.txt")).is_valid

    def test_real_word_document_is_accepted(self):
        result = validate_upload(upload(real_docx(), "essay.docx"))
        assert result.is_valid
        assert result.mime_type == DOCX_MIME


# --------------------------------------------------------------------- #
# Malformed file handling
# --------------------------------------------------------------------- #
class TestMalformedFiles:
    def test_truncated_docx_archive_is_malformed(self):
        data = real_docx()
        result = validate_upload(upload(data[: len(data) // 2], "essay.docx"))
        assert result.error_code == ValidationErrorCode.MALFORMED_FILE

    def test_text_ending_mid_character_is_invalid_encoding(self):
        data = "café".encode("utf-8")[:-1]
        result = validate_upload(upload(data, "a.txt"))
        assert result.error_code == ValidationErrorCode.INVALID_ENCODING

    def test_multibyte_character_split_across_read_chunks_is_accepted(self):
        # The validator reads 1 MiB chunks; a 3-byte character straddling the
        # boundary must not be reported as an encoding error.
        data = b"a" * (MB - 1) + "€".encode("utf-8") + b"tail"
        assert validate_upload(upload(data, "a.txt")).is_valid

    def test_nul_byte_after_first_chunk_is_detected(self):
        data = b"a" * (MB + 10) + b"\x00" + b"b" * 10
        result = validate_upload(upload(data, "a.txt"))
        assert result.error_code == ValidationErrorCode.CONTENT_MISMATCH

    @pytest.mark.parametrize(
        "filename,content",
        [
            ("a.pdf", b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog"),
            ("a.pdf", b"%PDF-1.7\n" + bytes(range(256)) * 4 + b"\n%%EOF"),
            ("a.docx", b"PK\x03\x04" + b"\x00" * 64),
            ("a.docx", real_docx()[:500]),
            ("a.txt", b"\xc3\x28 invalid utf-8"),
        ],
    )
    def test_extraction_of_malformed_files_raises_only_extraction_error(
        self, filename, content
    ):
        with pytest.raises(TextExtractionError) as exc_info:
            extract_text_from_bytes(content, filename=filename)
        assert exc_info.value.code in {
            ExtractionErrorCode.CORRUPTED_FILE,
            ExtractionErrorCode.NO_TEXT_CONTENT,
            ExtractionErrorCode.INVALID_ENCODING,
        }
        assert exc_info.value.message

    def test_zip_without_word_part_fails_extraction_gracefully(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
        with pytest.raises(TextExtractionError) as exc_info:
            extract_text_from_bytes(buf.getvalue(), filename="a.docx")
        assert exc_info.value.code == ExtractionErrorCode.CORRUPTED_FILE
