"""File storage backends for uploaded study materials.

``IFileStorage`` is the async interface used by the material service.
Two implementations are provided:

* ``S3FileStorage`` stores objects in AWS S3 or any S3-compatible service
  such as MinIO (set ``S3_ENDPOINT_URL``). boto3 is synchronous, so calls
  run in a worker thread to avoid blocking the event loop.
* ``LocalFileStorage`` stores files on disk under ``UPLOAD_DIRECTORY``,
  for development and tests.

Object keys are generated server-side as ``{user_id}/{uuid}{ext}``. The
client filename is never used in the key; it is kept as metadata together
with the upload timestamp, content type and size.

Requirements: 1.6 (preserve document metadata including upload timestamp
and original filename), 10.4.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import shutil
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union
from urllib.parse import quote, unquote

from backend.core.config import settings

FileContent = Union[bytes, BinaryIO]

_DEFAULT_CONTENT_TYPE = "application/octet-stream"
_SAFE_SEGMENT = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SAFE_FILENAME = re.compile(r"^[A-Za-z0-9_-]{1,128}(\.[a-z0-9]{1,10})?$")
_META_SUFFIX = ".meta.json"

# S3 user metadata keys (sent as x-amz-meta-*). Values must be ASCII,
# so the original filename is percent-encoded.
_META_ORIGINAL_FILENAME = "original-filename"
_META_UPLOADED_AT = "uploaded-at"
_META_USER_ID = "user-id"


class StorageError(Exception):
    """Base error raised by file storage backends."""


class StoredFileNotFoundError(StorageError):
    """The requested object does not exist."""


class InvalidStorageKeyError(StorageError, ValueError):
    """A key or user id is malformed or could escape the storage root."""


@dataclass(frozen=True)
class StoredFile:
    """Metadata describing a stored object."""

    key: str
    original_filename: str
    content_type: str
    size: int
    uploaded_at: datetime
    user_id: str


def _normalize_user_id(user_id: Union[str, uuid.UUID]) -> str:
    value = str(user_id)
    if not _SAFE_SEGMENT.match(value):
        raise InvalidStorageKeyError("Invalid user id for storage key.")
    return value


def _safe_extension(filename: Optional[str]) -> str:
    """Return a lowercase extension (with dot) if it is an allowed type."""
    if not filename:
        return ""
    ext = os.path.splitext(os.path.basename(filename))[1].lower().lstrip(".")
    allowed = {e.lower().lstrip(".") for e in settings.ALLOWED_FILE_TYPES}
    if ext in allowed and re.fullmatch(r"[a-z0-9]{1,10}", ext):
        return f".{ext}"
    return ""


def generate_storage_key(
    user_id: Union[str, uuid.UUID], original_filename: Optional[str]
) -> str:
    """Build a unique key ``{user_id}/{uuid}{ext}``.

    Only an allow-listed extension is taken from the client filename.
    """
    return f"{_normalize_user_id(user_id)}/{uuid.uuid4().hex}{_safe_extension(original_filename)}"


def validate_storage_key(key: str) -> str:
    """Ensure a key has the ``{user_id}/{name}`` shape produced by this module."""
    parts = key.split("/") if isinstance(key, str) else []
    if (
        len(parts) != 2
        or not _SAFE_SEGMENT.match(parts[0])
        or not _SAFE_FILENAME.match(parts[1])
    ):
        raise InvalidStorageKeyError(f"Invalid storage key: {key!r}")
    return key


def _clean_original_filename(filename: Optional[str]) -> str:
    """Keep only the base name of the client filename for metadata."""
    name = os.path.basename((filename or "").replace("\\", "/")).strip()
    return name[:255] or "unnamed"


def _as_stream(content: FileContent) -> BinaryIO:
    if isinstance(content, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(content))
    content.seek(0)
    return content


def _stream_size(stream: BinaryIO) -> int:
    position = stream.tell()
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(position)
    return size


class IFileStorage(ABC):
    """Async interface for storing uploaded files."""

    @abstractmethod
    async def upload(
        self,
        content: FileContent,
        *,
        user_id: Union[str, uuid.UUID],
        original_filename: Optional[str],
        content_type: Optional[str] = None,
    ) -> StoredFile:
        """Store content under a new unique key and return its metadata."""

    @abstractmethod
    async def download(self, key: str) -> bytes:
        """Return the object's bytes. Raises ``StoredFileNotFoundError``."""

    @abstractmethod
    async def get_metadata(self, key: str) -> StoredFile:
        """Return stored metadata. Raises ``StoredFileNotFoundError``."""

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete an object. Returns ``False`` if it did not exist."""

    @abstractmethod
    async def exists(self, key: str) -> bool:
        """Return whether an object exists."""


class LocalFileStorage(IFileStorage):
    """Stores files on the local filesystem with a JSON metadata sidecar."""

    def __init__(self, root: Union[str, Path, None] = None) -> None:
        self._root = Path(root or settings.UPLOAD_DIRECTORY).resolve()

    @property
    def root(self) -> Path:
        return self._root

    def _path(self, key: str) -> Path:
        validate_storage_key(key)
        path = (self._root / key).resolve()
        if self._root not in path.parents:
            raise InvalidStorageKeyError(f"Invalid storage key: {key!r}")
        return path

    @staticmethod
    def _meta_path(path: Path) -> Path:
        return path.with_name(path.name + _META_SUFFIX)

    async def upload(
        self,
        content: FileContent,
        *,
        user_id: Union[str, uuid.UUID],
        original_filename: Optional[str],
        content_type: Optional[str] = None,
    ) -> StoredFile:
        key = generate_storage_key(user_id, original_filename)
        path = self._path(key)
        stream = _as_stream(content)
        stored = StoredFile(
            key=key,
            original_filename=_clean_original_filename(original_filename),
            content_type=content_type or _DEFAULT_CONTENT_TYPE,
            size=_stream_size(stream),
            uploaded_at=datetime.now(timezone.utc),
            user_id=_normalize_user_id(user_id),
        )

        def _write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            # "xb" fails rather than overwrite if a key ever collides.
            with open(path, "xb") as out:
                shutil.copyfileobj(stream, out)
            meta = asdict(stored)
            meta["uploaded_at"] = stored.uploaded_at.isoformat()
            self._meta_path(path).write_text(json.dumps(meta), encoding="utf-8")

        try:
            await asyncio.to_thread(_write)
        finally:
            stream.seek(0)
        return stored

    async def download(self, key: str) -> bytes:
        path = self._path(key)
        try:
            return await asyncio.to_thread(path.read_bytes)
        except FileNotFoundError as exc:
            raise StoredFileNotFoundError(key) from exc

    async def get_metadata(self, key: str) -> StoredFile:
        meta_path = self._meta_path(self._path(key))
        try:
            raw = await asyncio.to_thread(meta_path.read_text, encoding="utf-8")
        except FileNotFoundError as exc:
            raise StoredFileNotFoundError(key) from exc
        data = json.loads(raw)
        data["uploaded_at"] = datetime.fromisoformat(data["uploaded_at"])
        return StoredFile(**data)

    async def delete(self, key: str) -> bool:
        path = self._path(key)

        def _delete() -> bool:
            existed = path.exists()
            path.unlink(missing_ok=True)
            self._meta_path(path).unlink(missing_ok=True)
            return existed

        return await asyncio.to_thread(_delete)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(self._path(key).is_file)


class S3FileStorage(IFileStorage):
    """Stores files in S3 or an S3-compatible service such as MinIO."""

    def __init__(
        self,
        bucket: Optional[str] = None,
        *,
        endpoint_url: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        region: Optional[str] = None,
        client: Any = None,
    ) -> None:
        self._bucket = bucket or settings.S3_BUCKET_NAME
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "s3",
                endpoint_url=endpoint_url or settings.S3_ENDPOINT_URL,
                aws_access_key_id=access_key or settings.S3_ACCESS_KEY,
                aws_secret_access_key=secret_key or settings.S3_SECRET_KEY,
                region_name=region or settings.S3_REGION,
                # Path-style addressing is required by MinIO.
                config=Config(s3={"addressing_style": "path"}),
            )
        self._client = client

    @property
    def bucket(self) -> str:
        return self._bucket

    @staticmethod
    def _is_not_found(exc: Exception) -> bool:
        from botocore.exceptions import ClientError

        if not isinstance(exc, ClientError):
            return False
        code = str(exc.response.get("Error", {}).get("Code", ""))
        return code in {"404", "NoSuchKey", "NotFound"}

    async def ensure_bucket(self) -> None:
        """Create the bucket if it does not exist (useful for local setups)."""
        from botocore.exceptions import ClientError

        def _ensure() -> None:
            try:
                self._client.head_bucket(Bucket=self._bucket)
            except ClientError:
                self._client.create_bucket(Bucket=self._bucket)

        await asyncio.to_thread(_ensure)

    async def upload(
        self,
        content: FileContent,
        *,
        user_id: Union[str, uuid.UUID],
        original_filename: Optional[str],
        content_type: Optional[str] = None,
    ) -> StoredFile:
        key = generate_storage_key(user_id, original_filename)
        stream = _as_stream(content)
        stored = StoredFile(
            key=key,
            original_filename=_clean_original_filename(original_filename),
            content_type=content_type or _DEFAULT_CONTENT_TYPE,
            size=_stream_size(stream),
            uploaded_at=datetime.now(timezone.utc),
            user_id=_normalize_user_id(user_id),
        )
        metadata = {
            _META_ORIGINAL_FILENAME: quote(stored.original_filename, safe=""),
            _META_UPLOADED_AT: stored.uploaded_at.isoformat(),
            _META_USER_ID: stored.user_id,
        }
        # put_object (single request, up to 5 GB) is enough for the 50 MB
        # upload limit and, unlike upload_fileobj, does not close the
        # caller's stream.
        try:
            await asyncio.to_thread(
                self._client.put_object,
                Bucket=self._bucket,
                Key=key,
                Body=stream,
                ContentLength=stored.size,
                ContentType=stored.content_type,
                Metadata=metadata,
            )
        except Exception as exc:
            raise StorageError(f"Failed to upload {key}") from exc
        finally:
            stream.seek(0)
        return stored

    async def download(self, key: str) -> bytes:
        validate_storage_key(key)

        def _get() -> bytes:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
            return response["Body"].read()

        try:
            return await asyncio.to_thread(_get)
        except Exception as exc:
            if self._is_not_found(exc):
                raise StoredFileNotFoundError(key) from exc
            raise StorageError(f"Failed to download {key}") from exc

    async def get_metadata(self, key: str) -> StoredFile:
        validate_storage_key(key)
        try:
            head = await asyncio.to_thread(
                self._client.head_object, Bucket=self._bucket, Key=key
            )
        except Exception as exc:
            if self._is_not_found(exc):
                raise StoredFileNotFoundError(key) from exc
            raise StorageError(f"Failed to read metadata for {key}") from exc
        meta = head.get("Metadata", {})
        uploaded_raw = meta.get(_META_UPLOADED_AT)
        uploaded_at = (
            datetime.fromisoformat(uploaded_raw)
            if uploaded_raw
            else head["LastModified"]
        )
        return StoredFile(
            key=key,
            original_filename=unquote(meta.get(_META_ORIGINAL_FILENAME, "unnamed")),
            content_type=head.get("ContentType", _DEFAULT_CONTENT_TYPE),
            size=int(head.get("ContentLength", 0)),
            uploaded_at=uploaded_at,
            user_id=meta.get(_META_USER_ID, key.split("/", 1)[0]),
        )

    async def exists(self, key: str) -> bool:
        validate_storage_key(key)
        try:
            await asyncio.to_thread(
                self._client.head_object, Bucket=self._bucket, Key=key
            )
            return True
        except Exception as exc:
            if self._is_not_found(exc):
                return False
            raise StorageError(f"Failed to check {key}") from exc

    async def delete(self, key: str) -> bool:
        # S3 DeleteObject succeeds for missing keys, so check first to
        # report whether anything was removed.
        if not await self.exists(key):
            return False
        try:
            await asyncio.to_thread(
                self._client.delete_object, Bucket=self._bucket, Key=key
            )
        except Exception as exc:
            raise StorageError(f"Failed to delete {key}") from exc
        return True


def create_file_storage(backend: Optional[str] = None) -> IFileStorage:
    """Build the storage backend selected by ``STORAGE_BACKEND``."""
    name = (backend or settings.STORAGE_BACKEND).lower()
    if name == "local":
        return LocalFileStorage()
    if name in {"s3", "minio"}:
        return S3FileStorage()
    raise ValueError(f"Unknown STORAGE_BACKEND: {name!r}")


_storage: Optional[IFileStorage] = None


def get_file_storage() -> IFileStorage:
    """Return a process-wide storage instance (usable as a FastAPI dependency)."""
    global _storage
    if _storage is None:
        _storage = create_file_storage()
    return _storage
