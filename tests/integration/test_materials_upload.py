"""API tests for ``POST /api/materials/upload`` (task 5.4, Requirements 1.1-1.6).

Drives the real application from ``create_app()`` over HTTP. The database is
an in-memory SQLite (same adaptation as ``test_auth_integration.py``), file
storage is ``LocalFileStorage`` in a temp directory, and the processing
dispatcher is the default in-memory implementation.
"""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from typing import AsyncIterator

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import MetaData, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool

from backend.core.config import settings
from backend.database.base import Base, get_db_session
from backend.infrastructure.file_storage import LocalFileStorage, get_file_storage
from backend.main import create_app
from backend.models.document import Document, DocumentType, UploadStatus
from backend.services.auth_service import AuthService, get_auth_service
from backend.services.processing_jobs import (
    InMemoryProcessingJobDispatcher,
    IProcessingJobDispatcher,
    ProcessingDispatchError,
    get_processing_job_dispatcher,
)
from backend.services.token_revocation import (
    InMemoryTokenRevocationStore,
    get_token_revocation_store,
)

SECRET = "materials-test-secret-key-not-for-production"
PASSWORD = "correct horse battery"
URL = "/api/materials/upload"

PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\ntrailer\n<< >>\n%%EOF\n"


@compiles(JSONB, "sqlite")
def _jsonb_as_json_on_sqlite(type_, compiler, **kw):  # pragma: no cover - DDL hook
    return "JSON"


def _sqlite_metadata(*tables: str) -> MetaData:
    """Copies of the given tables without PostgreSQL-only server defaults."""
    metadata = MetaData()
    for name in tables:
        table = Base.metadata.tables[name].to_metadata(metadata)
        table.c.id.server_default = None
        table.c.metadata.server_default = None
    return metadata


def _docx_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("word/document.xml", "<w:document/>")
    return buf.getvalue()


# --------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------- #
async def _make_factory(*tables: str):
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata(*tables).create_all)
    factory = async_sessionmaker(
        engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
    )
    return engine, factory


@pytest_asyncio.fixture
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine, factory = await _make_factory("users", "documents")
    yield factory
    await engine.dispose()


@pytest.fixture
def storage(tmp_path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path / "uploads")


@pytest.fixture
def dispatcher() -> InMemoryProcessingJobDispatcher:
    return InMemoryProcessingJobDispatcher()


def _build_app(factory, storage, dispatcher) -> FastAPI:
    app = create_app()

    async def override_db_session() -> AsyncIterator[AsyncSession]:
        session = factory()
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()

    auth = AuthService(SECRET, "HS256", access_token_expire_minutes=15)
    store = InMemoryTokenRevocationStore()
    app.dependency_overrides[get_db_session] = override_db_session
    app.dependency_overrides[get_auth_service] = lambda: auth
    app.dependency_overrides[get_token_revocation_store] = lambda: store
    app.dependency_overrides[get_file_storage] = lambda: storage
    app.dependency_overrides[get_processing_job_dispatcher] = lambda: dispatcher
    return app


@pytest.fixture
def app(session_factory, storage, dispatcher) -> FastAPI:
    return _build_app(session_factory, storage, dispatcher)


@pytest_asyncio.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


async def auth_headers(client, email="alice@example.com") -> dict:
    resp = await client.post(
        "/api/auth/register",
        json={"email": email, "password": PASSWORD, "full_name": "Alice"},
    )
    assert resp.status_code == 201
    resp = await client.post("/api/auth/login", json={"email": email, "password": PASSWORD})
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


async def upload(client, headers, filename, content, content_type="application/octet-stream",
                 document_type="notes", metadata=None):
    data = {"document_type": document_type}
    if metadata is not None:
        data["metadata"] = metadata
    return await client.post(
        URL, headers=headers, data=data,
        files={"file": (filename, content, content_type)},
    )


def stored_files(storage: LocalFileStorage) -> list:
    if not storage.root.exists():
        return []
    return [p for p in storage.root.rglob("*") if p.is_file() and not p.name.endswith(".meta.json")]


async def count_documents(factory) -> int:
    async with factory() as session:
        return await session.scalar(select(func.count()).select_from(Document))


# --------------------------------------------------------------------- #
# Success
# --------------------------------------------------------------------- #
class TestUploadSuccess:
    @pytest.mark.parametrize("filename,content,mime,doc_type", [
        ("Week 1 Notes.pdf", PDF_BYTES, "application/pdf", "notes"),
        ("syllabus.txt", "Unit 1: Algebra\nUnit 2: Calculus\n".encode(), "text/plain", "syllabus"),
        ("paper.docx", _docx_bytes(), "application/octet-stream", "past_paper"),
    ])
    async def test_upload_creates_document_stores_file_and_queues_job(
        self, client, session_factory, storage, dispatcher, filename, content, mime, doc_type
    ):
        headers = await auth_headers(client)
        resp = await upload(client, headers, filename, content, mime, doc_type,
                            metadata=json.dumps({"course": "MATH101"}))
        assert resp.status_code == 202, resp.text
        body = resp.json()
        assert body["status"] == "processing"
        assert body["file_name"] == filename
        assert body["file_size"] == len(content)
        assert body["document_type"] == doc_type

        async with session_factory() as session:
            doc = await session.get(Document, uuid.UUID(body["document_id"]))
        assert doc is not None
        # Req 1.6: original filename and upload timestamp are preserved.
        assert doc.file_name == filename
        assert doc.uploaded_at is not None
        assert doc.upload_status == UploadStatus.PROCESSING
        assert doc.document_type == DocumentType(doc_type)
        assert doc.mime_type == body["mime_type"]
        assert doc.metadata_ == {"course": "MATH101"}

        assert await storage.download(doc.file_path) == content
        meta = await storage.get_metadata(doc.file_path)
        assert meta.original_filename == filename

        job = dispatcher.get(body["processing_job_id"])
        assert job is not None
        assert job.document_id == doc.id and job.user_id == doc.user_id

    async def test_storage_key_does_not_use_client_filename(self, client, session_factory):
        headers = await auth_headers(client)
        resp = await upload(client, headers, "../../evil.pdf", PDF_BYTES, "application/pdf")
        assert resp.status_code == 202
        async with session_factory() as session:
            doc = await session.get(Document, uuid.UUID(resp.json()["document_id"]))
        assert doc.file_name == "evil.pdf"
        assert ".." not in doc.file_path and "evil" not in doc.file_path


# --------------------------------------------------------------------- #
# Validation failures
# --------------------------------------------------------------------- #
class TestUploadValidation:
    async def test_unsupported_format_lists_supported_formats(
        self, client, session_factory, storage
    ):
        headers = await auth_headers(client)
        resp = await upload(client, headers, "slides.pptx", b"PK\x03\x04junk")
        assert resp.status_code == 415
        detail = resp.json()["detail"]
        assert detail["code"] == "UNSUPPORTED_FORMAT"
        assert set(detail["supported_formats"]) == {"pdf", "txt", "docx"}
        for fmt in ("PDF", "TXT", "DOCX"):
            assert fmt in detail["message"]
        assert await count_documents(session_factory) == 0
        assert stored_files(storage) == []

    async def test_oversized_file_is_rejected(
        self, client, session_factory, storage, monkeypatch
    ):
        monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)
        headers = await auth_headers(client)
        content = b"a" * (1024 * 1024 + 1)
        resp = await upload(client, headers, "big.txt", content, "text/plain")
        assert resp.status_code == 413
        detail = resp.json()["detail"]
        assert detail["code"] == "FILE_TOO_LARGE"
        assert detail["max_size_bytes"] == 1024 * 1024
        assert "1 MB" in detail["message"]
        assert await count_documents(session_factory) == 0
        assert stored_files(storage) == []

    async def test_default_limit_is_50_mb(self):
        assert settings.MAX_UPLOAD_SIZE_MB == 50

    @pytest.mark.parametrize("filename,content,code", [
        ("notes.pdf", b"this is plain text, not a pdf", "CONTENT_MISMATCH"),
        ("notes.docx", PDF_BYTES, "CONTENT_MISMATCH"),
        ("notes.txt", b"\x00\x01\x02binary", "CONTENT_MISMATCH"),
        ("notes.txt", b"", "EMPTY_FILE"),
    ])
    async def test_content_problems_are_422(
        self, client, session_factory, storage, filename, content, code
    ):
        headers = await auth_headers(client)
        resp = await upload(client, headers, filename, content)
        assert resp.status_code == 422
        assert resp.json()["detail"]["code"] == code
        assert await count_documents(session_factory) == 0
        assert stored_files(storage) == []

    @pytest.mark.parametrize("data", [
        {"document_type": "homework"},
        {},
        {"document_type": "notes", "metadata": "not json"},
        {"document_type": "notes", "metadata": "[1, 2]"},
    ])
    async def test_invalid_form_fields_are_422(self, client, session_factory, data):
        headers = await auth_headers(client)
        resp = await client.post(
            URL, headers=headers, data=data,
            files={"file": ("n.pdf", PDF_BYTES, "application/pdf")},
        )
        assert resp.status_code == 422
        assert await count_documents(session_factory) == 0


# --------------------------------------------------------------------- #
# Authentication
# --------------------------------------------------------------------- #
class TestUploadAuth:
    @pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer not-a-jwt"}])
    async def test_unauthenticated_upload_is_401(self, client, session_factory, storage, headers):
        resp = await upload(client, headers, "n.pdf", PDF_BYTES, "application/pdf")
        assert resp.status_code == 401
        assert await count_documents(session_factory) == 0
        assert stored_files(storage) == []


# --------------------------------------------------------------------- #
# Failure handling
# --------------------------------------------------------------------- #
class TestUploadFailures:
    async def test_db_failure_removes_stored_file(self, storage, dispatcher):
        # No documents table: the INSERT fails after the file is stored.
        engine, factory = await _make_factory("users")
        try:
            app = _build_app(factory, storage, dispatcher)
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
                headers = await auth_headers(c)
                resp = await upload(c, headers, "n.pdf", PDF_BYTES, "application/pdf")
            assert resp.status_code == 503
            detail = resp.json()["detail"]
            assert detail["code"] == "DOCUMENT_NOT_SAVED"
            assert "documents" not in detail["message"].lower()
            assert stored_files(storage) == []
            assert dispatcher.jobs == []
        finally:
            await engine.dispose()

    async def test_dispatch_failure_marks_document_failed(
        self, app, client, session_factory
    ):
        class FailingDispatcher(IProcessingJobDispatcher):
            async def dispatch(self, *, document_id, user_id):
                raise ProcessingDispatchError("broker down")

        app.dependency_overrides[get_processing_job_dispatcher] = lambda: FailingDispatcher()
        headers = await auth_headers(client)
        resp = await upload(client, headers, "n.pdf", PDF_BYTES, "application/pdf")
        assert resp.status_code == 503
        detail = resp.json()["detail"]
        assert detail["code"] == "PROCESSING_UNAVAILABLE"
        assert "broker" not in detail["message"]
        async with session_factory() as session:
            doc = await session.get(Document, uuid.UUID(detail["document_id"]))
        assert doc.upload_status == UploadStatus.FAILED


def test_materials_router_is_mounted_in_app():
    from backend.main import app

    assert URL in {route.path for route in app.routes}

# --------------------------------------------------------------------- #
# Listing
# --------------------------------------------------------------------- #
LIST_URL = "/api/materials"


class TestListMaterials:
    async def test_requires_authentication(self, client):
        resp = await client.get(LIST_URL)
        assert resp.status_code == 401

    async def test_lists_own_uploads_newest_first_with_status(
        self, client, session_factory
    ):
        headers = await auth_headers(client)
        first = (await upload(client, headers, "first.txt", b"Unit 1\n", "text/plain")).json()
        second = (await upload(client, headers, "second.txt", b"Unit 2\n", "text/plain")).json()

        async with session_factory() as session:
            doc = await session.get(Document, uuid.UUID(first["document_id"]))
            doc.upload_status = UploadStatus.FAILED
            doc.processing_error = "No text could be found in this document."
            await session.commit()

        resp = await client.get(LIST_URL, headers=headers)

        assert resp.status_code == 200, resp.text
        documents = resp.json()["documents"]
        assert [d["file_name"] for d in documents] == ["second.txt", "first.txt"]
        by_name = {d["file_name"]: d for d in documents}
        assert by_name["second.txt"]["status"] == "processing"
        assert by_name["second.txt"]["processing_error"] is None
        assert by_name["second.txt"]["document_id"] == second["document_id"]
        assert by_name["first.txt"]["status"] == "failed"
        assert by_name["first.txt"]["processing_error"] == "No text could be found in this document."
        # SQLite drops the timezone; PostgreSQL keeps it. Compare the instant to the second.
        assert by_name["first.txt"]["uploaded_at"][:19] == first["uploaded_at"][:19]

    async def test_does_not_list_other_users_documents(self, client):
        alice = await auth_headers(client, "alice@example.com")
        bob = await auth_headers(client, "bob@example.com")
        await upload(client, alice, "alice.txt", b"Unit 1\n", "text/plain")

        resp = await client.get(LIST_URL, headers=bob)

        assert resp.status_code == 200
        assert resp.json() == {"documents": []}

    async def test_limit_is_validated_and_applied(self, client):
        headers = await auth_headers(client)
        for index in range(3):
            await upload(client, headers, f"n{index}.txt", b"Unit\n", "text/plain")

        assert (await client.get(LIST_URL, headers=headers, params={"limit": 2})).json()[
            "documents"
        ].__len__() == 2
        assert (await client.get(LIST_URL, headers=headers, params={"limit": 0})).status_code == 422
        assert (await client.get(LIST_URL, headers=headers, params={"limit": 201})).status_code == 422

    async def test_offset_pages_through_documents_newest_first(self, client):
        headers = await auth_headers(client)
        for index in range(3):
            await upload(client, headers, f"n{index}.txt", b"Unit\n", "text/plain")

        async def names(**params):
            resp = await client.get(LIST_URL, headers=headers, params=params)
            assert resp.status_code == 200, resp.text
            return [d["file_name"] for d in resp.json()["documents"]]

        everything = await names()
        assert len(everything) == 3
        assert await names(limit=2) == everything[:2]
        assert await names(limit=2, offset=2) == everything[2:]
        assert await names(offset=3) == []
        resp = await client.get(LIST_URL, headers=headers, params={"offset": -1})
        assert resp.status_code == 422