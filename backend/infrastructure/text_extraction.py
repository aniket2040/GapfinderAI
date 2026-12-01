"""Text extraction strategies for uploaded study materials.

Each supported format (PDF, plain text, DOCX) has its own ``ITextExtractor``.
``get_text_extractor`` selects an extractor by file extension or MIME type,
mirroring ``file_validation``. Extractors accept a filesystem path
(``extract``), raw bytes (``extract_bytes``) or a binary stream
(``extract_stream``), so content fetched from object storage does not need
to be written to disk first.

All failures are raised as ``TextExtractionError`` with a machine-readable
``code``; library-specific exceptions never escape this module.

Requirements: 1.1, 1.2, 1.3 (syllabi, notes and past papers uploaded as PDF,
DOCX or text are turned into plain text for topic extraction and chunking).
"""

from __future__ import annotations

import io
import logging
import os
import re
from abc import ABC, abstractmethod
from typing import BinaryIO, Optional

logger = logging.getLogger(__name__)


class ExtractionErrorCode:
    """Machine-readable error codes carried by ``TextExtractionError``."""

    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    FILE_NOT_FOUND = "FILE_NOT_FOUND"
    CORRUPTED_FILE = "CORRUPTED_FILE"
    ENCRYPTED_FILE = "ENCRYPTED_FILE"
    INVALID_ENCODING = "INVALID_ENCODING"
    NO_TEXT_CONTENT = "NO_TEXT_CONTENT"


class TextExtractionError(Exception):
    """Raised when text cannot be extracted from a document."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        mime_type: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.mime_type = mime_type

    def __repr__(self) -> str:
        return f"TextExtractionError(code={self.code!r}, message={self.message!r})"


_TRAILING_WS = re.compile(r"[ \t]+\n")
_EXCESS_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize line endings and collapse excess blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _TRAILING_WS.sub("\n", text)
    text = _EXCESS_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def _extension(filename: Optional[str]) -> str:
    if not filename:
        return ""
    return os.path.splitext(filename)[1].lower().lstrip(".")


class ITextExtractor(ABC):
    """Extracts plain text from a document of one specific format."""

    #: Canonical MIME type of the format.
    mime_type: str
    #: File extensions (without dot) handled by this extractor.
    extensions: tuple[str, ...]
    #: Additional MIME types clients commonly send for this format.
    mime_aliases: tuple[str, ...] = ()

    def extract(self, file_path: str) -> str:
        """Extract text from a file on disk."""
        if not os.path.isfile(file_path):
            raise TextExtractionError(
                ExtractionErrorCode.FILE_NOT_FOUND,
                f"File not found: {os.path.basename(file_path)}",
                mime_type=self.mime_type,
            )
        with open(file_path, "rb") as stream:
            return self.extract_stream(stream)

    def extract_bytes(self, data: bytes) -> str:
        """Extract text from in-memory file content."""
        return self.extract_stream(io.BytesIO(data))

    def extract_stream(self, stream: BinaryIO) -> str:
        """Extract text from a seekable binary stream.

        The stream is read from the start. Returns normalized text; raises
        ``TextExtractionError`` if the document is unreadable or has no text.
        """
        stream.seek(0)
        try:
            raw = self._extract(stream)
        except TextExtractionError:
            raise
        except Exception as exc:  # library errors vary widely; wrap them all
            logger.warning(
                "Text extraction failed",
                extra={"mime_type": self.mime_type, "error": repr(exc)},
            )
            raise TextExtractionError(
                ExtractionErrorCode.CORRUPTED_FILE,
                f"Could not read {self.format_name} file; it may be corrupted.",
                mime_type=self.mime_type,
            ) from exc
        text = normalize_text(raw)
        if not text:
            raise TextExtractionError(
                ExtractionErrorCode.NO_TEXT_CONTENT,
                f"No extractable text found in {self.format_name} file.",
                mime_type=self.mime_type,
            )
        return text

    @property
    def format_name(self) -> str:
        return self.extensions[0].upper()

    @abstractmethod
    def _extract(self, stream: BinaryIO) -> str:
        """Return raw text from the stream (positioned at 0)."""


class PDFTextExtractor(ITextExtractor):
    """Extracts text from PDFs page by page using pdfplumber."""

    mime_type = "application/pdf"
    extensions = ("pdf",)
    mime_aliases = ("application/x-pdf",)

    def _extract(self, stream: BinaryIO) -> str:
        import pdfplumber
        from pdfminer.pdfdocument import PDFEncryptionError, PDFPasswordIncorrect

        try:
            with pdfplumber.open(stream) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
        except Exception as exc:
            if _caused_by(exc, (PDFPasswordIncorrect, PDFEncryptionError)):
                raise TextExtractionError(
                    ExtractionErrorCode.ENCRYPTED_FILE,
                    "PDF is password-protected and cannot be read.",
                    mime_type=self.mime_type,
                ) from exc
            raise
        # Blank line between pages keeps page boundaries visible to chunking.
        text = "\n\n".join(page for page in pages if page.strip())
        if text.strip():
            return text
        return self._ocr_fallback(stream)

    def _ocr_fallback(self, stream: BinaryIO) -> str:
        """OCR a PDF with no text layer (scanned pages); '' if OCR is unavailable."""
        from backend.infrastructure.ocr import ocr_available, ocr_pdf_pages

        if not ocr_available():
            logger.info("PDF has no text layer and OCR is not installed")
            return ""
        logger.info("PDF has no text layer; running OCR")
        stream.seek(0)
        return ocr_pdf_pages(stream.read())


class DocxTextExtractor(ITextExtractor):
    """Extracts paragraphs and tables, in document order, using python-docx."""

    mime_type = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    extensions = ("docx",)

    def _extract(self, stream: BinaryIO) -> str:
        import docx
        from docx.table import Table

        document = docx.Document(stream)
        blocks: list[str] = []
        for block in document.iter_inner_content():
            if isinstance(block, Table):
                blocks.extend(self._table_rows(block))
            elif block.text.strip():
                blocks.append(block.text)
        return "\n".join(blocks)

    @staticmethod
    def _table_rows(table) -> list[str]:
        rows: list[str] = []
        for row in table.rows:
            cells: list[str] = []
            seen: set[int] = set()
            for cell in row.cells:
                # Merged cells are returned once per grid column; keep one copy.
                if id(cell._tc) in seen:
                    continue
                seen.add(id(cell._tc))
                cells.append(cell.text.strip())
            if any(cells):
                rows.append("\t".join(cells))
        return rows


class PlainTextExtractor(ITextExtractor):
    """Decodes UTF-8 text files (an optional BOM is removed)."""

    mime_type = "text/plain"
    extensions = ("txt",)

    def _extract(self, stream: BinaryIO) -> str:
        data = stream.read()
        try:
            return data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise TextExtractionError(
                ExtractionErrorCode.INVALID_ENCODING,
                "Text file must be UTF-8 encoded.",
                mime_type=self.mime_type,
            ) from exc


def _caused_by(exc: BaseException, types: tuple[type, ...]) -> bool:
    """True if ``exc`` or anything in its cause/context chain is one of ``types``."""
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, types):
            return True
        # pdfplumber wraps pdfminer errors and keeps the original in args.
        if any(isinstance(arg, types) for arg in current.args):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


class TextExtractorRegistry:
    """Maps file extensions and MIME types to text extractors."""

    def __init__(self, extractors: list[ITextExtractor]) -> None:
        self._by_extension: dict[str, ITextExtractor] = {}
        self._by_mime: dict[str, ITextExtractor] = {}
        for extractor in extractors:
            self.register(extractor)

    def register(self, extractor: ITextExtractor) -> None:
        for ext in extractor.extensions:
            self._by_extension[ext.lower()] = extractor
        for mime in (extractor.mime_type, *extractor.mime_aliases):
            self._by_mime[mime.lower()] = extractor

    @property
    def supported_extensions(self) -> list[str]:
        return sorted(self._by_extension)

    def get_extractor(
        self, filename: Optional[str] = None, content_type: Optional[str] = None
    ) -> Optional[ITextExtractor]:
        """Select an extractor, preferring the file extension over MIME type."""
        ext = _extension(filename)
        if ext:
            return self._by_extension.get(ext)
        if content_type:
            mime = content_type.split(";", 1)[0].strip().lower()
            return self._by_mime.get(mime)
        return None

    def require_extractor(
        self, filename: Optional[str] = None, content_type: Optional[str] = None
    ) -> ITextExtractor:
        extractor = self.get_extractor(filename, content_type)
        if extractor is None:
            formats = ", ".join(ext.upper() for ext in self.supported_extensions)
            raise TextExtractionError(
                ExtractionErrorCode.UNSUPPORTED_FORMAT,
                f"Unsupported file format. Supported formats: {formats}.",
                mime_type=content_type,
            )
        return extractor


default_registry = TextExtractorRegistry(
    [PDFTextExtractor(), PlainTextExtractor(), DocxTextExtractor()]
)


def get_text_extractor(
    filename: Optional[str] = None, content_type: Optional[str] = None
) -> Optional[ITextExtractor]:
    """Return the extractor for a file, or ``None`` if the format is unsupported."""
    return default_registry.get_extractor(filename, content_type)


def extract_text(file_path: str, content_type: Optional[str] = None) -> str:
    """Extract text from a file on disk, choosing the extractor by extension."""
    return default_registry.require_extractor(file_path, content_type).extract(
        file_path
    )


def extract_text_from_bytes(
    data: bytes, filename: Optional[str] = None, content_type: Optional[str] = None
) -> str:
    """Extract text from in-memory content (e.g. downloaded from object storage)."""
    return default_registry.require_extractor(filename, content_type).extract_bytes(
        data
    )
