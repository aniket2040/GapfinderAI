"""File validation strategies for uploaded study materials.

Each supported format (PDF, plain text, DOCX) has its own
``FileValidationStrategy`` that checks size limits and verifies the file
content matches the declared type. ``get_validation_strategy`` selects a
strategy by file extension or MIME type, and ``validate_upload`` is the
single entry point for callers such as the upload endpoint.

Security checks (Req 10.4, 10.6):

* The file content is checked against the format's magic bytes, so the
  extension or MIME type sent by the client cannot disguise another format.
* The declared MIME type must be one of the supported types or a generic
  type browsers send for downloads (``DECLARED_MIME_ALLOWLIST``). Types such
  as ``text/html`` or ``image/png`` are rejected even for a ``.pdf`` name.
  The validated format decides the stored MIME type, not the declared one.
* File names with control characters (for example NUL, used to hide an
  extension) are rejected.

Requirements: 1.4 (invalid formats return specific errors listing the
supported formats), 1.5 (files larger than the limit are rejected),
10.4, 10.6.
"""

from __future__ import annotations

import codecs
import os
import unicodedata
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import BinaryIO, Optional, Protocol

from backend.core.config import settings

_READ_CHUNK_SIZE = 1024 * 1024  # 1 MiB

#: Generic MIME types clients send when they do not know the file type
#: (some also send a ZIP type for DOCX files, which are ZIP containers).
GENERIC_MIME_TYPES = frozenset(
    {
        "application/octet-stream",
        "binary/octet-stream",
        "application/x-download",
        "application/force-download",
        "application/zip",
        "application/x-zip-compressed",
    }
)


class UploadLike(Protocol):
    """Subset of ``fastapi.UploadFile`` used by the validators."""

    file: BinaryIO
    filename: Optional[str]
    content_type: Optional[str]


class ValidationErrorCode:
    """Machine-readable error codes returned in ``ValidationResult``."""

    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    UNSUPPORTED_MIME_TYPE = "UNSUPPORTED_MIME_TYPE"
    INVALID_FILENAME = "INVALID_FILENAME"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    EMPTY_FILE = "EMPTY_FILE"
    CONTENT_MISMATCH = "CONTENT_MISMATCH"
    INVALID_ENCODING = "INVALID_ENCODING"
    MALFORMED_FILE = "MALFORMED_FILE"


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating a single uploaded file."""

    is_valid: bool
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    file_size: int = 0
    mime_type: Optional[str] = None
    details: dict = field(default_factory=dict)

    @classmethod
    def ok(cls, file_size: int, mime_type: str) -> "ValidationResult":
        return cls(is_valid=True, file_size=file_size, mime_type=mime_type)

    @classmethod
    def fail(
        cls,
        error_code: str,
        error_message: str,
        file_size: int = 0,
        mime_type: Optional[str] = None,
        **details: object,
    ) -> "ValidationResult":
        return cls(
            is_valid=False,
            error_code=error_code,
            error_message=error_message,
            file_size=file_size,
            mime_type=mime_type,
            details=dict(details),
        )


def max_upload_size_bytes() -> int:
    """Configured maximum upload size in bytes (default 50 MB)."""
    return settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024


def _file_size(stream: BinaryIO) -> int:
    """Return the stream size without consuming it."""
    position = stream.tell()
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(position)
    return size


def _extension(filename: Optional[str]) -> str:
    if not filename:
        return ""
    return os.path.splitext(filename)[1].lower().lstrip(".")


def _normalize_mime(content_type: Optional[str]) -> str:
    """Lowercased MIME type without parameters such as ``; charset=utf-8``."""
    if not content_type:
        return ""
    return content_type.split(";", 1)[0].strip().lower()


def _has_control_chars(value: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" for ch in value)


class FileValidationStrategy(ABC):
    """Validates an uploaded file of one specific format."""

    #: Canonical MIME type of the format.
    mime_type: str
    #: File extensions (without dot) handled by this strategy.
    extensions: tuple[str, ...]
    #: Additional MIME types clients commonly send for this format.
    mime_aliases: tuple[str, ...] = ()

    def __init__(self, max_size_bytes: Optional[int] = None) -> None:
        self._max_size_bytes = max_size_bytes

    @property
    def max_size_bytes(self) -> int:
        if self._max_size_bytes is not None:
            return self._max_size_bytes
        return max_upload_size_bytes()

    def validate(self, file: UploadLike) -> ValidationResult:
        """Validate size and content. The stream is rewound afterwards."""
        stream = file.file
        stream.seek(0)
        try:
            size = _file_size(stream)
            if size == 0:
                return ValidationResult.fail(
                    ValidationErrorCode.EMPTY_FILE,
                    "The uploaded file is empty.",
                    file_size=0,
                    mime_type=self.mime_type,
                )
            if size > self.max_size_bytes:
                limit_mb = self.max_size_bytes / (1024 * 1024)
                return ValidationResult.fail(
                    ValidationErrorCode.FILE_TOO_LARGE,
                    f"File is too large ({size / (1024 * 1024):.1f} MB). "
                    f"Maximum allowed size is {limit_mb:g} MB.",
                    file_size=size,
                    mime_type=self.mime_type,
                    max_size_bytes=self.max_size_bytes,
                )
            error = self._validate_content(stream)
            if error is not None:
                code, message = error
                return ValidationResult.fail(
                    code, message, file_size=size, mime_type=self.mime_type
                )
            return ValidationResult.ok(file_size=size, mime_type=self.mime_type)
        finally:
            stream.seek(0)

    @abstractmethod
    def _validate_content(self, stream: BinaryIO) -> Optional[tuple[str, str]]:
        """Check format-specific content.

        The stream is positioned at 0. Return ``None`` when valid, otherwise
        an ``(error_code, error_message)`` tuple.
        """


class PDFValidationStrategy(FileValidationStrategy):
    """PDF files: ``%PDF-`` magic bytes and an end-of-file marker."""

    mime_type = "application/pdf"
    extensions = ("pdf",)
    mime_aliases = ("application/x-pdf",)

    _MAGIC = b"%PDF-"
    _EOF_MARKER = b"%%EOF"
    # The PDF spec allows junk before the header; readers search the first 1 KB.
    _HEADER_SEARCH_BYTES = 1024
    _TRAILER_SEARCH_BYTES = 2048

    def _validate_content(self, stream: BinaryIO) -> Optional[tuple[str, str]]:
        header = stream.read(self._HEADER_SEARCH_BYTES)
        if self._MAGIC not in header:
            return (
                ValidationErrorCode.CONTENT_MISMATCH,
                "File content is not a valid PDF (missing PDF header).",
            )
        size = _file_size(stream)
        stream.seek(max(0, size - self._TRAILER_SEARCH_BYTES))
        if self._EOF_MARKER not in stream.read():
            return (
                ValidationErrorCode.MALFORMED_FILE,
                "PDF file appears to be truncated or corrupted (missing %%EOF marker).",
            )
        return None


class TextValidationStrategy(FileValidationStrategy):
    """Plain-text files: must decode as UTF-8 and contain no NUL bytes."""

    mime_type = "text/plain"
    extensions = ("txt",)

    def _validate_content(self, stream: BinaryIO) -> Optional[tuple[str, str]]:
        # utf-8-sig accepts an optional BOM.
        decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="strict")
        try:
            while chunk := stream.read(_READ_CHUNK_SIZE):
                if b"\x00" in chunk:
                    return (
                        ValidationErrorCode.CONTENT_MISMATCH,
                        "File appears to be binary, not plain text.",
                    )
                decoder.decode(chunk)
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            return (
                ValidationErrorCode.INVALID_ENCODING,
                "Text file must be UTF-8 encoded.",
            )
        return None


class DocxValidationStrategy(FileValidationStrategy):
    """DOCX files: ZIP container holding a Word document part."""

    mime_type = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    extensions = ("docx",)

    _ZIP_MAGIC = b"PK\x03\x04"
    _REQUIRED_PARTS = ("[Content_Types].xml", "word/document.xml")

    def _validate_content(self, stream: BinaryIO) -> Optional[tuple[str, str]]:
        if stream.read(len(self._ZIP_MAGIC)) != self._ZIP_MAGIC:
            return (
                ValidationErrorCode.CONTENT_MISMATCH,
                "File content is not a valid DOCX document.",
            )
        stream.seek(0)
        try:
            with zipfile.ZipFile(stream) as archive:
                names = set(archive.namelist())
        except zipfile.BadZipFile:
            return (
                ValidationErrorCode.MALFORMED_FILE,
                "DOCX file is corrupted or not a valid archive.",
            )
        missing = [part for part in self._REQUIRED_PARTS if part not in names]
        if missing:
            return (
                ValidationErrorCode.CONTENT_MISMATCH,
                "File is a ZIP archive but not a Word document.",
            )
        return None


class FileValidatorRegistry:
    """Maps file extensions and MIME types to validation strategies."""

    def __init__(self, strategies: list[FileValidationStrategy]) -> None:
        self._by_extension: dict[str, FileValidationStrategy] = {}
        self._by_mime: dict[str, FileValidationStrategy] = {}
        for strategy in strategies:
            self.register(strategy)

    def register(self, strategy: FileValidationStrategy) -> None:
        for ext in strategy.extensions:
            self._by_extension[ext.lower()] = strategy
        for mime in (strategy.mime_type, *strategy.mime_aliases):
            self._by_mime[mime.lower()] = strategy

    @property
    def supported_extensions(self) -> list[str]:
        allowed = {ext.lower() for ext in settings.ALLOWED_FILE_TYPES}
        return sorted(ext for ext in self._by_extension if ext in allowed)

    def unsupported_format_message(self) -> str:
        formats = ", ".join(ext.upper() for ext in self.supported_extensions)
        return f"Unsupported file format. Supported formats: {formats}."

    def get_strategy(
        self, filename: Optional[str], content_type: Optional[str] = None
    ) -> Optional[FileValidationStrategy]:
        """Select a strategy, preferring the file extension over MIME type.

        Browsers often send generic MIME types (e.g. ``application/octet-stream``),
        so the extension is the primary key. Content checks in the strategy
        catch files whose extension does not match their bytes.
        """
        allowed = set(self.supported_extensions)
        ext = _extension(filename)
        if ext:
            strategy = self._by_extension.get(ext)
            return strategy if ext in allowed else None
        if content_type:
            mime = content_type.split(";", 1)[0].strip().lower()
            strategy = self._by_mime.get(mime)
            if strategy and any(e in allowed for e in strategy.extensions):
                return strategy
        return None

    def is_declared_mime_allowed(self, content_type: Optional[str]) -> bool:
        """Whether a client-declared MIME type is acceptable for an upload.

        Missing, generic and supported MIME types are accepted. Any other
        type (``text/html``, ``image/png``, ...) is rejected. A supported
        type that differs from the file's format is accepted here because
        the magic-byte check decides the real format.
        """
        mime = _normalize_mime(content_type)
        return not mime or mime in GENERIC_MIME_TYPES or mime in self._by_mime

    def validate(self, file: UploadLike) -> ValidationResult:
        strategy = self.get_strategy(file.filename, file.content_type)
        if strategy is None:
            return ValidationResult.fail(
                ValidationErrorCode.UNSUPPORTED_FORMAT,
                self.unsupported_format_message(),
                mime_type=file.content_type,
                supported_formats=self.supported_extensions,
            )
        if file.filename and _has_control_chars(file.filename):
            return ValidationResult.fail(
                ValidationErrorCode.INVALID_FILENAME,
                "The file name must not contain control characters.",
                mime_type=strategy.mime_type,
            )
        if not self.is_declared_mime_allowed(file.content_type):
            return ValidationResult.fail(
                ValidationErrorCode.UNSUPPORTED_MIME_TYPE,
                f"The file type '{_normalize_mime(file.content_type)[:100]}' is not "
                f"allowed. {self.unsupported_format_message()}",
                mime_type=strategy.mime_type,
                supported_formats=self.supported_extensions,
            )
        return strategy.validate(file)


default_registry = FileValidatorRegistry(
    [PDFValidationStrategy(), TextValidationStrategy(), DocxValidationStrategy()]
)


def get_validation_strategy(
    filename: Optional[str], content_type: Optional[str] = None
) -> Optional[FileValidationStrategy]:
    """Return the strategy for a file, or ``None`` if the format is unsupported."""
    return default_registry.get_strategy(filename, content_type)


def validate_upload(file: UploadLike) -> ValidationResult:
    """Validate an uploaded file with the default registry."""
    return default_registry.validate(file)
