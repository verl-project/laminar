# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Metadata-only tensor batches backed by a shared directory of immutable CPU tensors."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import overload
from uuid import uuid4

import torch
from tensordict import TensorDict


@dataclass(frozen=True)
class _Span:
    """A half-open range of rows in a single stored tensor."""

    key: str
    start: int
    stop: int

    def __post_init__(self):
        if not isinstance(self.key, str) or not re.fullmatch("[0-9a-f]{32}", self.key):
            raise ValueError("Invalid storage key")
        if type(self.start) is not int or type(self.stop) is not int or not 0 <= self.start <= self.stop:
            raise ValueError("Invalid tensor span")

    def __len__(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class TensorRef:
    """Ordered row ranges, possibly spanning multiple stored tensors."""

    spans: tuple[_Span, ...]

    def __len__(self) -> int:
        return sum(map(len, self.spans))

    def slice(self, start: int, stop: int) -> TensorRef:
        if start >= stop:
            # Keep one reference so an empty slice retains the original dtype and trailing shape.
            first = self.spans[0]
            return TensorRef((_Span(first.key, first.start, first.start),))
        selected = []
        offset = 0
        for span in self.spans:
            left = max(start - offset, 0)
            right = min(stop - offset, len(span))
            if left < right:
                selected.append(_Span(span.key, span.start + left, span.start + right))
            offset += len(span)
            if offset >= stop:
                break
        return TensorRef(tuple(selected))


class FileStorage:
    """Shared filesystem storage. Each process chooses its own trusted mount point."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, span: _Span) -> Path:
        path = self.root / f"{span.key}.pt"
        if path.is_symlink():
            raise ValueError("Symlinks are not valid tensor files")
        return path

    def put(self, tensor: torch.Tensor) -> TensorRef:
        if not isinstance(tensor, torch.Tensor) or tensor.is_nested or tensor.layout != torch.strided:
            raise TypeError("FileStorage requires dense tensors")
        span = _Span(uuid4().hex, 0, len(tensor))
        path = self._path(span)
        # torch.save preserves underlying storage. Copy views to avoid storing unrelated rows.
        data = tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
        stream = path.open("xb")
        try:
            with stream:
                torch.save(data, stream)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return TensorRef((span,))

    def _read(self, span: _Span) -> torch.Tensor:
        data = torch.load(self._path(span), map_location="cpu", mmap=True, weights_only=True)
        if not isinstance(data, torch.Tensor) or span.stop > len(data):
            raise ValueError("Tensor span exceeds the stored tensor")
        return data[span.start : span.stop]

    def get(self, ref: TensorRef) -> torch.Tensor:
        parts = [self._read(span) for span in ref.spans]
        if any(part.dtype != parts[0].dtype for part in parts):
            raise ValueError("Cannot concatenate tensors with different dtypes")
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def release(self, ref: TensorRef) -> None:
        for span in ref.spans:
            self._path(span).unlink(missing_ok=True)


class NeoProto(ABC):
    """Transport metadata alone. The receiving process binds its local storage backend."""

    def __reduce__(self):
        return type(self).from_meta, (self.to_meta(),)

    @abstractmethod
    def to_meta(self) -> dict: ...

    @classmethod
    @abstractmethod
    def from_meta(cls, meta: dict, storage: FileStorage | None = None): ...

    @abstractmethod
    def to_local(self, storage: FileStorage | None = None): ...

    def materialize(self, storage: FileStorage | None = None):
        return self.to_local(storage)


class NeoTensorDict(NeoProto):
    """Flat tensor fields with one batch dimension. All aliases share the original files.

    Keep the original batches alive until all requests consuming their refs have completed.
    Then call release() on each original input/output batch. Slices and concatenations do
    not acquire ownership and require no cleanup of their own.
    """

    def __init__(self, batch_size: int, storage: FileStorage | None = None):
        if type(batch_size) is not int or batch_size < 0:
            raise ValueError("Invalid batch size")
        self.batch_size = batch_size
        self._storage = storage
        self._fields: dict[str, TensorRef] = {}

    @classmethod
    def from_tensordict(cls, batch: TensorDict, storage: FileStorage) -> NeoTensorDict:
        if len(batch.batch_size) != 1:
            raise ValueError("Expected one batch dimension")
        result = cls(len(batch), storage)
        try:
            for name, value in batch.items():
                result[name] = storage.put(value)
        except BaseException:
            result.release()
            raise
        return result

    def __len__(self) -> int:
        return self.batch_size

    def keys(self):
        return self._fields.keys()

    def __contains__(self, key: str) -> bool:
        return key in self._fields

    def __setitem__(self, key: str, ref: TensorRef) -> None:
        if not isinstance(key, str) or not isinstance(ref, TensorRef) or not ref.spans:
            raise TypeError("Expected a field name and a tensor reference")
        if len(ref) != self.batch_size:
            raise ValueError(f"Field {key!r} has {len(ref)} rows, expected {self.batch_size}")
        self._fields[key] = ref

    @overload
    def __getitem__(self, key: str) -> TensorRef: ...

    @overload
    def __getitem__(self, key: slice) -> NeoTensorDict: ...

    def __getitem__(self, key: str | slice) -> TensorRef | NeoTensorDict:
        if isinstance(key, str):
            return self._fields[key]
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("Expected a field name or a contiguous batch slice")
        start, stop, _ = key.indices(self.batch_size)
        result = type(self)(max(0, stop - start), self._storage)
        for name, ref in self._fields.items():
            result[name] = ref.slice(start, stop)
        return result

    @classmethod
    def cat(cls, parts: list[NeoTensorDict]) -> NeoTensorDict:
        if not parts:
            raise ValueError("Expected at least one batch")
        first = parts[0]
        if any(part.keys() != first.keys() for part in parts):
            raise ValueError("Batch fields must match")
        stores = {part._storage.root: part._storage for part in parts if part._storage is not None}
        if len(stores) > 1:
            raise ValueError("Batch storage roots must match")
        result = cls(sum(map(len, parts)), next(iter(stores.values()), None))
        for name in first.keys():
            result[name] = TensorRef(tuple(span for part in parts for span in part[name].spans))
        return result

    def to_meta(self) -> dict:
        return {
            "batch_size": self.batch_size,
            "fields": {key: [asdict(span) for span in ref.spans] for key, ref in self._fields.items()},
        }

    @classmethod
    def from_meta(cls, meta: dict, storage: FileStorage | None = None) -> NeoTensorDict:
        if (
            not isinstance(meta, dict)
            or meta.keys() != {"batch_size", "fields"}
            or not isinstance(meta["fields"], dict)
        ):
            raise ValueError("Invalid NeoTensorDict metadata")
        result = cls(meta["batch_size"], storage)
        for key, spans in meta["fields"].items():
            result[key] = TensorRef(tuple(_Span(**span) for span in spans))
        return result

    def _resolve(self, storage: FileStorage | None) -> FileStorage:
        store = storage or self._storage
        if store is None:
            raise ValueError("A local storage backend is required")
        return store

    def to_local(self, storage: FileStorage | None = None) -> TensorDict:
        store = self._resolve(storage)
        return TensorDict({key: store.get(ref) for key, ref in self._fields.items()}, batch_size=[self.batch_size])

    def release(self, storage: FileStorage | None = None) -> None:
        """Delete the referenced files, invalidating all other aliases of those files."""
        store = self._resolve(storage)
        for ref in self._fields.values():
            store.release(ref)
