"""Unit tests for file storage backends (local disk and S3 via moto)."""

import io
import re
import uuid
from datetime import datetime, timezone

import boto3
import pytest
from moto import mock_aws

from backend.infrastructure.file_storage import (
    InvalidStorageKeyError,
    LocalFileStorage,
    S3FileStorage,
    StoredFileNotFoundError,
    create_file_storage,
    generate_storage_key,
    validate_storage_key,
)

BUCKET = "test-bucket"
USER_ID = uuid.UUID("11111111-2222-3333-4444-555555555555")
KEY_PATTERN = re.compile(rf"^{USER_ID}/[0-9a-f]{{32}}\.pdf$")


@pytest.fixture
def local_storage(tmp_path):
    return LocalFileStorage(tmp_path)


@pytest.fixture
def s3_storage(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        storage = S3FileStorage(BUCKET, client=client)
        client.create_bucket(Bucket=BUCKET)
        yield storage


@pytest.fixture(params=["local", "s3"])
def storage(request):
    return request.getfixturevalue(f"{request.param}_storage")


class TestKeyGeneration:
    def test_key_is_scoped_by_user_and_unique(self):
        a = generate_storage_key(USER_ID, "notes.pdf")
        b = generate_storage_key(USER_ID, "notes.pdf")
        assert KEY_PATTERN.match(a)
        assert a != b

    def test_client_filename_not_used_in_key(self):
        key = generate_storage_key(USER_ID, "../../etc/passwd.PDF")
        assert KEY_PATTERN.match(key)
        assert "passwd" not in key

    def test_disallowed_extension_dropped(self):
        key = generate_storage_key(USER_ID, "evil.exe")
        assert re.fullmatch(rf"{USER_ID}/[0-9a-f]{{32}}", key)

    @pytest.mark.parametrize("user_id", ["../x", "a/b", "", "a b"])
    def test_invalid_user_id_rejected(self, user_id):
        with pytest.raises(InvalidStorageKeyError):
            generate_storage_key(user_id, "a.pdf")

    @pytest.mark.parametrize(
        "key", ["../secret", "u/../../x", "u/a.pdf.meta.json", "nouser", "/abs/a.pdf"]
    )
    def test_invalid_keys_rejected(self, key):
        with pytest.raises(InvalidStorageKeyError):
            validate_storage_key(key)


class TestStorageBackends:
    async def test_upload_download_roundtrip_and_metadata(self, storage):
        before = datetime.now(timezone.utc)
        stored = await storage.upload(
            b"%PDF-1.4 hello",
            user_id=USER_ID,
            original_filename="Chapter 1 – Notes.pdf",
            content_type="application/pdf",
        )

        assert KEY_PATTERN.match(stored.key)
        assert stored.size == len(b"%PDF-1.4 hello")
        assert await storage.exists(stored.key)
        assert await storage.download(stored.key) == b"%PDF-1.4 hello"

        meta = await storage.get_metadata(stored.key)
        assert meta.original_filename == "Chapter 1 – Notes.pdf"
        assert meta.content_type == "application/pdf"
        assert meta.user_id == str(USER_ID)
        assert meta.size == stored.size
        assert meta.uploaded_at >= before.replace(microsecond=0)
        assert meta.uploaded_at == stored.uploaded_at

    async def test_upload_accepts_stream_and_rewinds(self, storage):
        stream = io.BytesIO(b"plain text")
        stream.read()
        stored = await storage.upload(
            stream, user_id=USER_ID, original_filename="a.txt"
        )
        assert stream.tell() == 0
        assert await storage.download(stored.key) == b"plain text"

    async def test_original_filename_path_stripped(self, storage):
        stored = await storage.upload(
            b"x", user_id=USER_ID, original_filename="C:\\Users\\me\\syllabus.txt"
        )
        meta = await storage.get_metadata(stored.key)
        assert meta.original_filename == "syllabus.txt"

    async def test_delete(self, storage):
        stored = await storage.upload(
            b"x", user_id=USER_ID, original_filename="a.txt"
        )
        assert await storage.delete(stored.key) is True
        assert not await storage.exists(stored.key)
        assert await storage.delete(stored.key) is False

    async def test_missing_key_raises_not_found(self, storage):
        key = f"{USER_ID}/{uuid.uuid4().hex}.pdf"
        with pytest.raises(StoredFileNotFoundError):
            await storage.download(key)
        with pytest.raises(StoredFileNotFoundError):
            await storage.get_metadata(key)

    async def test_traversal_key_rejected(self, storage):
        with pytest.raises(InvalidStorageKeyError):
            await storage.download("../../etc/passwd")


def test_s3_object_has_metadata_headers(s3_storage):
    import asyncio

    stored = asyncio.run(
        s3_storage.upload(b"x", user_id=USER_ID, original_filename="a.pdf")
    )
    head = s3_storage._client.head_object(Bucket=BUCKET, Key=stored.key)
    assert head["Metadata"]["original-filename"] == "a.pdf"
    assert head["Metadata"]["uploaded-at"] == stored.uploaded_at.isoformat()


def test_create_file_storage_selects_backend():
    assert isinstance(create_file_storage("local"), LocalFileStorage)
    with pytest.raises(ValueError):
        create_file_storage("ftp")
