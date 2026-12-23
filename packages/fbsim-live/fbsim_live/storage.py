"""Object storage over a GCS bucket (gs://bucket[/prefix]) or a local folder mirroring one.

Writes are conditional: `expect` is ABSENT (create only), a token from read() (unchanged since
read), or ANY. A failed condition raises Conflict.
"""

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Protocol

ABSENT = "absent"
ANY = "any"


class Conflict(RuntimeError):
    """A conditional write found the object in a different state than expected."""


class Storage(Protocol):
    root: str

    def read(self, path: str) -> tuple[bytes, object] | None: ...

    def write(self, path: str, data: bytes, expect: object) -> None: ...

    def list(self, prefix: str) -> list[str]: ...


class LocalStorage:
    """A folder on disk; tokens are content hashes. Not safe for concurrent writers."""

    def __init__(self, root: str | Path):
        self.base = Path(root).expanduser().resolve()
        self.root = str(self.base)

    def _path(self, path: str) -> Path:
        p = (self.base / path).resolve()
        if self.base not in p.parents:
            raise ValueError(f"path {path!r} is outside {self.base}")
        return p

    def read(self, path: str) -> tuple[bytes, object] | None:
        p = self._path(path)
        if not p.is_file():
            return None
        data = p.read_bytes()
        return data, hashlib.sha256(data).hexdigest()

    def write(self, path: str, data: bytes, expect: object) -> None:
        p = self._path(path)
        current = self.read(path)
        if expect == ABSENT and current is not None:
            raise Conflict(f"{p} already exists")
        if expect not in (ABSENT, ANY) and (current is None or current[1] != expect):
            raise Conflict(f"{p} changed since it was read")
        p.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=f".{p.name}.")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o666 & ~_umask())  # mkstemp makes 0600 files; give them the usual mode
        if expect == ABSENT:
            try:
                os.link(tmp, p)  # fails if p appeared meanwhile
            except FileExistsError:
                raise Conflict(f"{p} already exists") from None
            finally:
                os.unlink(tmp)
        else:
            os.replace(tmp, p)

    def list(self, prefix: str) -> list[str]:
        """Paths of the objects under prefix (a folder), sorted."""
        top = self._path(prefix)
        if not top.is_dir():
            return []
        return sorted(p.relative_to(self.base).as_posix() for p in top.rglob("*")
                      if p.is_file() and not p.name.startswith("."))


class GcsStorage:
    """gs://bucket[/prefix]; tokens are object generations."""

    def __init__(self, url: str, project: str | None = None):
        from google.cloud import storage

        bucket, _, prefix = url.removeprefix("gs://").partition("/")
        if not bucket:
            raise ValueError(f"bad bucket url {url!r}")
        self.root = url.rstrip("/")
        self.prefix = prefix.strip("/")
        self.bucket = storage.Client(project=project).bucket(bucket)

    def _name(self, path: str) -> str:
        return f"{self.prefix}/{path}" if self.prefix else path

    def read(self, path: str) -> tuple[bytes, object] | None:
        from google.api_core.exceptions import NotFound, PreconditionFailed

        blob = self.bucket.get_blob(self._name(path))
        if blob is None:
            return None
        try:
            return blob.download_as_bytes(if_generation_match=blob.generation), blob.generation
        except (NotFound, PreconditionFailed):
            raise Conflict(f"{self.root}/{path} changed while being read") from None

    def write(self, path: str, data: bytes, expect: object) -> None:
        from google.api_core.exceptions import PreconditionFailed

        kwargs = {} if expect == ANY else {"if_generation_match": 0 if expect == ABSENT else expect}
        try:
            self.bucket.blob(self._name(path)).upload_from_string(data, content_type=_content_type(path), **kwargs)
        except PreconditionFailed:
            # A create whose response was lost is retried and fails: the object is then ours.
            if expect == ABSENT and (got := self.read(path)) is not None and got[0] == data:
                return
            raise Conflict(f"{self.root}/{path} already exists or changed since it was read") from None

    def list(self, prefix: str) -> list[str]:
        """Paths of the objects under prefix (a folder), sorted."""
        start = self._name(prefix.strip("/")) + "/"
        cut = len(self.prefix) + 1 if self.prefix else 0
        return sorted(b.name[cut:] for b in self.bucket.client.list_blobs(self.bucket, prefix=start))


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _content_type(path: str) -> str:
    if path.endswith(".gz"):
        return "application/gzip"
    if path.endswith(".html"):
        return "text/html; charset=utf-8"
    if path.endswith(".png"):
        return "image/png"
    if path.endswith(".log"):
        return "text/plain; charset=utf-8"
    if path.endswith(".cty"):
        return "application/octet-stream"
    return "application/x-ndjson" if path.endswith(".jsonl") else "application/json"


def open_bucket(env, bucket: str, local_root: str | Path) -> Storage:
    """The logical bucket ("private" or "public") of an environment."""
    name = env.buckets[bucket]
    return LocalStorage(Path(local_root) / name) if env.is_local else GcsStorage(f"gs://{name}", env.project)
