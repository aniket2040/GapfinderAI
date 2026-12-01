"""Tests for input validation and sanitization (task 25.1, Req 10.4, 10.6)."""

import ast
import io
import pathlib
import uuid
from dataclasses import dataclass
from typing import BinaryIO, Optional

import pytest
from pydantic import ValidationError

from backend.ai.retrieval.keyword_search import (
    KeywordSearchError,
    build_keyword_query,
    build_tsquery_text,
)
from backend.api.routes.assistant import MessageRequest
from backend.api.routes.auth import RegisterRequest
from backend.api.routes.materials import _parse_metadata
from backend.api.routes.plans import ActivityCompleteRequest
from backend.api.routes.quizzes import QuizGenerateRequest
from backend.api.routes.teacher import CreateClassRequest, EnrollRequest
from backend.core.sanitization import (
    sanitize_filename,
    sanitize_json_value,
    sanitize_text,
    strip_control_chars,
)
from backend.infrastructure.file_validation import ValidationErrorCode, validate_upload

XSS = "<script>alert(1)</script>"
XSS_ESCAPED = "&lt;script&gt;alert(1)&lt;/script&gt;"
PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
BACKEND_DIR = pathlib.Path(__file__).resolve().parents[2] / "backend"


# --------------------------------------------------------------------- #
# Sanitization helpers
# --------------------------------------------------------------------- #
class TestSanitizeText:
    def test_escapes_html(self):
        assert sanitize_text(XSS) == XSS_ESCAPED
        assert sanitize_text("Q&A <b>") == "Q&amp;A &lt;b&gt;"

    def test_removes_control_and_bidi_characters(self):
        assert sanitize_text("a\x00b\x07c\u202ed") == "abcd"

    def test_single_line_collapses_whitespace(self):
        assert sanitize_text("  a \n\t b  ") == "a b"

    def test_multiline_keeps_newlines(self):
        assert sanitize_text("a\r\nb\rc\x00", multiline=True) == "a\nb\nc"

    def test_unicode_text_is_kept(self):
        assert sanitize_text("Zoë – 数学") == "Zoë – 数学"

    def test_length_checked_after_escaping(self):
        assert sanitize_text("<<", max_length=8) == "&lt;&lt;"
        with pytest.raises(ValueError):
            sanitize_text("<<", max_length=7)

    @pytest.mark.parametrize("value", ["", "a b", XSS, "x\x00y", "\u202e", "é" * 5])
    def test_output_has_no_angle_brackets_or_control_chars(self, value):
        once = sanitize_text(value)
        assert "<" not in once and ">" not in once
        assert not any(ord(ch) < 32 for ch in once)

    def test_strip_control_chars_does_not_escape(self):
        assert strip_control_chars("1 < 2\x00") == "1 < 2"

    def test_json_values_are_sanitized_recursively(self):
        value = {"k<": [XSS, 1, {"n": "a\x00"}], "ok": True}
        assert sanitize_json_value(value) == {
            "k&lt;": [XSS_ESCAPED, 1, {"n": "a"}],
            "ok": True,
        }

    def test_json_nesting_is_limited(self):
        value: object = "x"
        for _ in range(20):
            value = [value]
        with pytest.raises(ValueError):
            sanitize_json_value(value)


class TestSanitizeFilename:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("notes.pdf", "notes.pdf"),
            ("../../etc/passwd", "passwd"),
            ("C:\\Users\\me\\a.txt", "a.txt"),
            ("a\x00.pdf", "a.pdf"),
            ("<img src=x>.pdf", "&lt;img src=x&gt;.pdf"),
            ("", "unnamed"),
            (None, "unnamed"),
            ("dir/", "unnamed"),
        ],
    )
    def test_cleaning(self, raw, expected):
        assert sanitize_filename(raw) == expected

    def test_result_fits_column_after_escaping(self):
        assert len(sanitize_filename("<" * 400)) <= 255


# --------------------------------------------------------------------- #
# Pydantic request models
# --------------------------------------------------------------------- #
class TestRequestModels:
    def test_register_name_is_escaped(self):
        body = RegisterRequest(email="a@b.com", password="longenough1", full_name=f" {XSS} ")
        assert body.full_name == XSS_ESCAPED

    @pytest.mark.parametrize("name", ["", "   ", "\x00\x01", "\u202e"])
    def test_register_blank_name_rejected(self, name):
        with pytest.raises(ValidationError):
            RegisterRequest(email="a@b.com", password="longenough1", full_name=name)

    def test_register_name_too_long_after_escaping_rejected(self):
        with pytest.raises(ValidationError):
            RegisterRequest(email="a@b.com", password="longenough1", full_name="<" * 100)

    def test_class_fields_are_escaped(self):
        body = CreateClassRequest(name=XSS, description=f"line1\n{XSS}\x00")
        assert body.name == XSS_ESCAPED
        assert body.description == f"line1\n{XSS_ESCAPED}"

    def test_class_description_none_stays_none(self):
        assert CreateClassRequest(name="Bio").description is None

    @pytest.mark.parametrize("email", ["a@b.com\x00", "a" * 300 + "@b.com"])
    def test_enroll_rejects_bad_emails(self, email):
        with pytest.raises(ValidationError):
            EnrollRequest(emails=[email])

    def test_enroll_accepts_normal_emails(self):
        assert EnrollRequest(emails=[" A@B.com "]).emails == [" A@B.com "]

    def test_activity_notes_are_escaped(self):
        body = ActivityCompleteRequest(notes=f"{XSS}\nok")
        assert body.notes == f"{XSS_ESCAPED}\nok"

    def test_quiz_title_is_escaped_and_blank_becomes_none(self):
        base = dict(topic_ids=[uuid.uuid4()], question_count=3)
        assert QuizGenerateRequest(**base, title=XSS).title == XSS_ESCAPED
        assert QuizGenerateRequest(**base, title="  \x00 ").title is None

    def test_assistant_question_keeps_text_but_drops_control_chars(self):
        assert MessageRequest(question="Is 1 < 2?\x00").question == "Is 1 < 2?"

    def test_unknown_fields_still_rejected(self):
        with pytest.raises(ValidationError):
            CreateClassRequest(name="x", admin=True)


class TestUploadMetadata:
    def test_strings_are_escaped(self):
        assert _parse_metadata('{"course": "<b>x</b>"}') == {"course": "&lt;b&gt;x&lt;/b&gt;"}

    def test_deep_nesting_rejected(self):
        raw = "[" * 30 + "]" * 30
        raw = '{"a": ' + raw + "}"
        with pytest.raises(Exception) as exc_info:
            _parse_metadata(raw)
        assert getattr(exc_info.value, "status_code", None) == 422


# --------------------------------------------------------------------- #
# SQL injection prevention
# --------------------------------------------------------------------- #
class TestSqlInjectionPrevention:
    @pytest.mark.parametrize(
        "term", ["a'; DROP TABLE users;--", "a | b", "a:*", "!a", "a&b", "a b", ""]
    )
    def test_tsquery_text_rejects_operators_and_quotes(self, term):
        with pytest.raises(KeywordSearchError):
            build_tsquery_text([term])

    def test_keyword_query_binds_values_as_parameters(self):
        user_id = uuid.uuid4()
        stmt = build_keyword_query("alpha | beta", user_id=user_id, top_k=5)
        compiled = stmt.compile()
        assert "alpha | beta" in compiled.params.values()
        assert str(user_id) not in str(compiled)
        assert "alpha" not in str(compiled)

    def test_no_sql_is_built_from_strings(self):
        """No ``text()``, ``execute()`` or ``exec_driver_sql()`` call gets an
        f-string, ``%`` / ``+`` expression or ``.format()`` result."""
        offenders = []
        for path in BACKEND_DIR.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if name not in {"text", "execute", "exec_driver_sql"}:
                    continue
                arg = node.args[0]
                dynamic = isinstance(arg, (ast.JoinedStr, ast.BinOp)) or (
                    isinstance(arg, ast.Call)
                    and isinstance(arg.func, ast.Attribute)
                    and arg.func.attr == "format"
                )
                if dynamic:
                    offenders.append(f"{path.relative_to(BACKEND_DIR)}:{node.lineno}")
        assert offenders == []


# --------------------------------------------------------------------- #
# File upload validation
# --------------------------------------------------------------------- #
@dataclass
class FakeUpload:
    file: BinaryIO
    filename: Optional[str]
    content_type: Optional[str] = None


def upload(data: bytes, filename: Optional[str], content_type: Optional[str] = None):
    return FakeUpload(io.BytesIO(data), filename, content_type)


class TestUploadSecurity:
    @pytest.mark.parametrize(
        "mime",
        [None, "", "application/pdf", "application/octet-stream", "text/plain; charset=utf-8"],
    )
    def test_allowed_declared_mime_types(self, mime):
        assert validate_upload(upload(PDF_BYTES, "a.pdf", mime)).is_valid

    @pytest.mark.parametrize(
        "mime", ["text/html", "image/png", "application/x-msdownload", "application/javascript"]
    )
    def test_disallowed_declared_mime_types(self, mime):
        result = validate_upload(upload(PDF_BYTES, "a.pdf", mime))
        assert result.error_code == ValidationErrorCode.UNSUPPORTED_MIME_TYPE
        assert "PDF" in result.error_message

    def test_filename_with_control_characters_rejected(self):
        result = validate_upload(upload(PDF_BYTES, "evil.exe\x00.pdf", "application/pdf"))
        assert result.error_code == ValidationErrorCode.INVALID_FILENAME

    @pytest.mark.parametrize(
        "content", [b"<html><script>alert(1)</script></html>", b"MZ\x90\x00", b"\x89PNG\r\n\x1a\n"]
    )
    def test_disguised_content_rejected_by_magic_bytes(self, content):
        result = validate_upload(upload(content, "a.pdf", "application/pdf"))
        assert not result.is_valid
        assert result.error_code in {
            ValidationErrorCode.CONTENT_MISMATCH,
            ValidationErrorCode.MALFORMED_FILE,
        }
