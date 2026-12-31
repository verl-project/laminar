# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Process-local connections to the stores trusted by this Laminar job."""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Protocol
from urllib.parse import urlsplit

_DEFAULT_CHUNK_BYTES = 4 * 1024**2
_MAX_CHUNK_BYTES = 64 * 1024**2
_DEFAULT_MATERIALIZE_BYTES = 512 * 1024**2
_CONFIG_ENV = "LAMINAR_TENSOR_STORE"


def valid_name(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", value) is not None


class _KV(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes | None: ...
    def delete_many(self, keys: list[str]) -> None: ...


class _FileKV:
    def __init__(self, root: str, namespace: str):
        self.root = Path(root).resolve() / namespace
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ValueError("Tensor store namespace directory must not be a symlink")

    def put(self, key: str, data: bytes) -> None:
        with tempfile.NamedTemporaryFile(dir=self.root) as stream:
            stream.write(data)
            stream.flush()
            os.link(stream.name, self.root / key)

    def get(self, key: str) -> bytes | None:
        try:
            fd = os.open(self.root / key, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            return None
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError("Tensor store entry is not a regular file")
            return stream.read(_MAX_CHUNK_BYTES + 1)

    def delete_many(self, keys: list[str]) -> None:
        first_error = None
        for key in keys:
            try:
                (self.root / key).unlink(missing_ok=True)
            except OSError as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error


class _KvrocksKV:
    def __init__(self, url: str, namespace: str, ttl: int | None):
        try:
            import redis
            from redis.backoff import NoBackoff
            from redis.retry import Retry
        except ImportError as exc:
            raise RuntimeError("Install the kvrocks extra to use a Kvrocks tensor store") from exc

        parsed = urlsplit(url)
        if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname or parsed.query or parsed.fragment:
            raise ValueError("Expected a redis:// or rediss:// endpoint without query parameters or a fragment")
        self._error = redis.RedisError
        self._prefix = f"laminar:{namespace}:"
        self._ttl = ttl
        tls = {"ssl_check_hostname": True} if parsed.scheme == "rediss" else {}
        pool = redis.BlockingConnectionPool.from_url(
            url,
            protocol=2,
            max_connections=4,
            timeout=5,
            socket_connect_timeout=5,
            socket_timeout=10,
            retry=Retry(NoBackoff(), 0),
            **tls,
        )
        self._client = redis.Redis.from_pool(pool)

    def _execute(self, operation: str, key: str, *args, **kwargs):
        try:
            return getattr(self._client, operation)(self._prefix + key, *args, **kwargs)
        except self._error as exc:
            raise OSError(f"Kvrocks {operation} failed ({type(exc).__name__})") from None

    def put(self, key: str, data: bytes) -> None:
        if not self._execute("set", key, data, nx=True, ex=self._ttl):
            raise FileExistsError("Tensor block already exists")

    def get(self, key: str) -> bytes | None:
        return self._execute("get", key)

    def delete_many(self, keys: list[str]) -> None:
        try:
            self._client.delete(*(self._prefix + key for key in keys))
        except self._error as exc:
            raise OSError(f"Kvrocks delete failed ({type(exc).__name__})") from None


@dataclass(frozen=True)
class _Runtime:
    namespace: str
    write_store: str
    chunk_bytes: int
    max_materialize_bytes: int
    stores: dict[str, _KV]

    def store(self, store_id: str) -> _KV:
        if store_id not in self.stores:
            raise ValueError(f"Unknown tensor store: {store_id!r}")
        return self.stores[store_id]


_runtime: _Runtime | None = None
_config: str | None = None
_lock = Lock()


def initialize_storage(config: dict | None = None) -> None:
    """Configure NeoProto once per process, before creating or consuming tensor references."""
    global _runtime, _config
    if config is None:
        value = os.environ.get(_CONFIG_ENV)
        if value is None:
            raise RuntimeError(f"Configure {_CONFIG_ENV} before initializing tensor storage")
        try:
            config = json.loads(value)
        except ValueError:
            raise ValueError(f"{_CONFIG_ENV} must contain a JSON object") from None
    if not isinstance(config, dict) or config.keys() - {
        "namespace",
        "write_store",
        "stores",
        "chunk_bytes",
        "max_materialize_bytes",
        "ttl_seconds",
    }:
        raise ValueError("Invalid tensor storage configuration")
    namespace, writer, specs = (config.get(key) for key in ("namespace", "write_store", "stores"))
    chunks = config.get("chunk_bytes", _DEFAULT_CHUNK_BYTES)
    max_materialize = config.get("max_materialize_bytes", _DEFAULT_MATERIALIZE_BYTES)
    ttl = config.get("ttl_seconds")
    if not valid_name(namespace) or not valid_name(writer) or not isinstance(specs, dict) or writer not in specs:
        raise ValueError("Expected a valid namespace, stores and write_store in tensor storage configuration")
    if type(chunks) is not int or not 1 <= chunks <= _MAX_CHUNK_BYTES:
        raise ValueError("chunk_bytes must be between 1 byte and 64 MiB")
    if type(max_materialize) is not int or max_materialize <= 0:
        raise ValueError("max_materialize_bytes must be a positive integer")
    if ttl is not None and (type(ttl) is not int or ttl <= 0):
        raise ValueError("ttl_seconds must be a positive integer")
    for name, spec in specs.items():
        if not valid_name(name) or not isinstance(spec, dict):
            raise ValueError("Invalid tensor store definition")
        if (
            spec.get("backend") == "file"
            and spec.keys() == {"backend", "root"}
            and isinstance(spec["root"], str)
            and spec["root"]
        ):
            if ttl is not None:
                raise ValueError("ttl_seconds is only supported by Kvrocks stores")
        elif spec.get("backend") == "kvrocks" and spec.keys() == {"backend", "url"} and isinstance(spec["url"], str):
            pass
        else:
            raise ValueError("Expected a file store with root or a Kvrocks store with url")

    fingerprint = json.dumps(config, sort_keys=True)
    with _lock:
        if _runtime is not None:
            if _config != fingerprint:
                raise RuntimeError("Tensor storage is already initialized with a different configuration")
            return
        stores = {
            name: _FileKV(spec["root"], namespace)
            if spec["backend"] == "file"
            else _KvrocksKV(spec["url"], namespace, ttl)
            for name, spec in specs.items()
        }
        _runtime = _Runtime(namespace, writer, chunks, max_materialize, stores)
        _config = fingerprint


def runtime(namespace: str | None = None) -> _Runtime:
    if _runtime is None:
        raise RuntimeError("Tensor storage is not initialized; call initialize_storage() at startup")
    if namespace is not None and namespace != _runtime.namespace:
        raise ValueError("Tensor reference belongs to a different job namespace")
    return _runtime
