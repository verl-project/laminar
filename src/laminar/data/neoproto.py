# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Versioned references to immutable, row-major CPU tensor blocks."""

from __future__ import annotations

import logging
import math
import re
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, replace
from itertools import batched
from typing import overload
from uuid import uuid4

import torch
from tensordict import TensorDict

from ._storage import _MAX_CHUNK_BYTES, runtime, valid_name

_VERSION = 1
_DTYPES = {
    str(t).removeprefix("torch."): t
    for t in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
}
_ITEM_SIZES = {name: torch.empty((), dtype=dtype).element_size() for name, dtype in _DTYPES.items()}


@dataclass(frozen=True)
class _Span:
    store_id: str
    key: str
    block_rows: int
    start: int
    stop: int

    def __post_init__(self):
        if not valid_name(self.store_id):
            raise ValueError("Invalid tensor store ID")
        if not isinstance(self.key, str) or not re.fullmatch(r"[0-9a-f]{32}", self.key):
            raise ValueError("Invalid storage key")
        if any(type(n) is not int for n in (self.block_rows, self.start, self.stop)) or not (
            0 <= self.start < self.stop <= self.block_rows
        ):
            raise ValueError("Invalid tensor span")

    def __len__(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class TensorRef:
    """An ordered view of rows, independent of store and trainer topology."""

    namespace: str
    dtype: str
    shape: tuple[int, ...]
    spans: tuple[_Span, ...]

    def __post_init__(self):
        if not valid_name(self.namespace) or not isinstance(self.dtype, str) or self.dtype not in _DTYPES:
            raise ValueError("Invalid tensor namespace or dtype")
        if not self.shape or any(type(n) is not int or not 0 <= n <= 2**31 - 1 for n in self.shape):
            raise ValueError("Invalid tensor shape")
        if sum(map(len, self.spans)) != (self.shape[0] if math.prod(self.shape[1:]) else 0):
            raise ValueError("Tensor span rows do not match shape")
        row_bytes = math.prod(self.shape[1:]) * _ITEM_SIZES[self.dtype]
        if any(s.block_rows * row_bytes > _MAX_CHUNK_BYTES for s in self.spans):
            raise ValueError("Tensor block exceeds the maximum size")

    def __len__(self) -> int:
        return self.shape[0]

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * _ITEM_SIZES[self.dtype]

    def slice(self, start: int, stop: int) -> TensorRef:
        if any(type(n) is not int for n in (start, stop)) or not 0 <= start <= len(self) or not 0 <= stop <= len(self):
            raise ValueError("Tensor slice is out of bounds")
        selected = []
        offset = 0
        for span in self.spans:
            left, right = max(start - offset, 0), min(stop - offset, len(span))
            if left < right:
                selected.append(replace(span, start=span.start + left, stop=span.start + right))
            offset += len(span)
            if offset >= stop:
                break
        return replace(self, shape=(max(0, stop - start), *self.shape[1:]), spans=tuple(selected))


def _delete_blocks(namespace: str, blocks: set[tuple[str, str]]) -> None:
    if not blocks:
        return
    stores = runtime(namespace)
    grouped: dict[str, list[str]] = {}
    for store_id, key in sorted(blocks):
        grouped.setdefault(store_id, []).append(key)
    first_error = None
    for store_id, keys in grouped.items():
        for chunk in batched(keys, 1024):
            try:
                stores.store(store_id).delete_many(list(chunk))
                blocks.difference_update((store_id, key) for key in chunk)
            except OSError as exc:
                if first_error is None:
                    first_error = exc
                break  # Avoid repeating network timeouts against the same store.

    if first_error is not None:
        raise first_error


class NeoProto(ABC):
    """Transport references, never tensor bytes or storage connections."""

    def __reduce__(self):
        return type(self).from_meta, (self.to_meta(),)

    @abstractmethod
    def to_meta(self) -> dict: ...

    @classmethod
    @abstractmethod
    def from_meta(cls, meta: dict): ...

    @abstractmethod
    def to_local(self): ...

    def materialize(self):
        return self.to_local()

    @staticmethod
    def _write_tensor(tensor: torch.Tensor, owned: set[tuple[str, str]]) -> TensorRef:
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.is_nested
            or tensor.layout != torch.strided
            or tensor.ndim < 1
        ):
            raise TypeError("NeoProto requires dense tensors with a row dimension")
        dtype = str(tensor.dtype).removeprefix("torch.")
        if dtype not in _DTYPES:
            raise TypeError(f"Unsupported tensor dtype: {dtype}")
        if tensor.is_meta:
            raise TypeError("NeoProto cannot store a metadata-only tensor")
        ctx = runtime()
        shape = tuple(tensor.shape)
        if not tensor.numel():
            return TensorRef(ctx.namespace, dtype, shape, ())
        row_bytes = math.prod(shape[1:]) * _ITEM_SIZES[dtype]
        if row_bytes > ctx.chunk_bytes:
            raise ValueError(f"Tensor row ({row_bytes} bytes) exceeds chunk_bytes ({ctx.chunk_bytes})")
        rows = ctx.chunk_bytes // row_bytes
        store = ctx.store(ctx.write_store)
        spans = []
        for start in range(0, shape[0], rows):
            part = tensor[start : start + rows].detach().resolve_conj().resolve_neg().cpu().contiguous()
            payload = part.reshape(-1).unsqueeze(-1).view(torch.uint8).numpy().tobytes()
            key = uuid4().hex
            block = (ctx.write_store, key)
            # Track even a timed-out write: the store may already have committed it.
            owned.add(block)
            try:
                store.put(key, payload)
            except FileExistsError:
                owned.remove(block)
                raise
            spans.append(_Span(ctx.write_store, key, len(part), 0, len(part)))
        return TensorRef(ctx.namespace, dtype, shape, tuple(spans))

    @staticmethod
    def _read_tensor(ref: TensorRef) -> torch.Tensor:
        ctx = runtime(ref.namespace)
        dtype = _DTYPES[ref.dtype]
        output = torch.empty(ref.shape, dtype=dtype, device="cpu")
        if not ref.spans:
            return output
        row_bytes = math.prod(ref.shape[1:]) * _ITEM_SIZES[ref.dtype]
        # Group by destination, read identical blocks once, and copy into logical row order.
        groups: dict[str, dict[str, list[tuple[int, _Span]]]] = {}
        cursor = 0
        for span in ref.spans:
            groups.setdefault(span.store_id, {}).setdefault(span.key, []).append((cursor, span))
            cursor += len(span)
        for store_id, blocks in groups.items():
            store = ctx.store(store_id)
            for key, refs in blocks.items():
                raw = store.get(key)
                if raw is None:
                    raise FileNotFoundError(f"Tensor block is missing from store {store_id!r}")
                for offset, span in refs:
                    if len(raw) != span.block_rows * row_bytes:
                        raise ValueError("Tensor block size does not match reference metadata")
                    # Make a writable buffer for PyTorch and never alias a store's data.
                    buf = bytearray(memoryview(raw)[span.start * row_bytes : span.stop * row_bytes])
                    output[offset : offset + len(span)].copy_(
                        torch.frombuffer(buf, dtype=dtype).reshape(len(span), *ref.shape[1:])
                    )
        return output


class NeoTensorDict(NeoProto):
    """Flat fields of tensor references. Slices, joins and assignments borrow blocks."""

    def __init__(self, batch_size: int):
        if type(batch_size) is not int or batch_size < 0:
            raise ValueError("Invalid batch size")
        self.batch_size = batch_size
        self._namespace = runtime().namespace
        self._fields: dict[str, TensorRef] = {}
        self._owned: set[tuple[str, str]] = set()

    @classmethod
    def from_tensordict(cls, batch: TensorDict) -> NeoTensorDict:
        if len(batch.batch_size) != 1:
            raise ValueError("Expected one batch dimension")
        result = cls(len(batch))
        try:
            for name, value in batch.items():
                result[name] = cls._write_tensor(value, result._owned)
        except BaseException:
            try:
                result.release()
            except OSError:
                logging.exception("Failed to clean up incomplete NeoProto write")
            raise
        return result

    def __len__(self) -> int:
        return self.batch_size

    def keys(self):
        return self._fields.keys()

    def __contains__(self, key: str) -> bool:
        return key in self._fields

    def __setitem__(self, key: str, ref: TensorRef) -> None:
        if not isinstance(key, str) or not isinstance(ref, TensorRef):
            raise TypeError("Expected a field name and a tensor reference")
        if ref.namespace != self._namespace:
            raise ValueError("Tensor reference belongs to a different job namespace")
        if len(ref) != self.batch_size:
            raise ValueError(f"Field {key!r} has {len(ref)} rows, expected {self.batch_size}")
        for span in ref.spans:
            runtime(self._namespace).store(span.store_id)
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
        result = type(self)(max(0, stop - start))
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
        if any(part._namespace != first._namespace for part in parts):
            raise ValueError("Batch namespaces must match")
        runtime(first._namespace)
        result = cls(sum(map(len, parts)))
        for name in first.keys():
            ref = first[name]
            if any((part[name].dtype, part[name].shape[1:]) != (ref.dtype, ref.shape[1:]) for part in parts):
                raise ValueError(f"Field {name!r} dtype and trailing shape must match")
            result[name] = replace(
                ref,
                shape=(len(result), *ref.shape[1:]),
                spans=tuple(span for part in parts for span in part[name].spans),
            )
        return result

    def field_meta(self, key: str) -> tuple[tuple[int, ...], torch.dtype]:
        ref = self[key]
        return ref.shape, _DTYPES[ref.dtype]

    def to_meta(self) -> dict:
        return {
            "version": _VERSION,
            "namespace": self._namespace,
            "batch_size": self.batch_size,
            "fields": {
                name: {"dtype": ref.dtype, "shape": list(ref.shape), "spans": [asdict(span) for span in ref.spans]}
                for name, ref in self._fields.items()
            },
        }

    @classmethod
    def from_meta(cls, meta: dict, *, take_ownership: bool = False) -> NeoTensorDict:
        """Rebuild borrowed references, or accept an explicit owner handoff."""
        if (
            not isinstance(meta, dict)
            or meta.keys() != {"version", "namespace", "batch_size", "fields"}
            or type(meta["version"]) is not int
            or meta["version"] != _VERSION
            or not valid_name(meta["namespace"])
            or not isinstance(meta["fields"], dict)
        ):
            raise ValueError("Invalid or unsupported NeoTensorDict metadata")
        namespace = meta["namespace"]
        runtime(namespace)
        result = cls(meta["batch_size"])
        for name, field in meta["fields"].items():
            if (
                not isinstance(field, dict)
                or field.keys() != {"dtype", "shape", "spans"}
                or not isinstance(field["shape"], list)
                or not isinstance(field["spans"], list)
            ):
                raise ValueError("Invalid tensor field metadata")
            spans = []
            for span in field["spans"]:
                if not isinstance(span, dict) or span.keys() != {"store_id", "key", "block_rows", "start", "stop"}:
                    raise ValueError("Invalid tensor span metadata")
                spans.append(_Span(**span))
            result[name] = TensorRef(namespace, field["dtype"], tuple(field["shape"]), tuple(spans))
        if take_ownership:
            # Only complete blocks are produced by Trainer results. A view is not a handoff.
            refs = [span for ref in result._fields.values() for span in ref.spans]
            if any(span.start != 0 or span.stop != span.block_rows for span in refs):
                raise ValueError("Cannot take ownership of a partial tensor block")
            result._owned = {(span.store_id, span.key) for span in refs}
        return result

    def to_local(self) -> TensorDict:
        limit = runtime(self._namespace).max_materialize_bytes
        size = sum(ref.nbytes for ref in self._fields.values())
        if size > limit:
            raise ValueError(f"Tensor batch ({size} bytes) exceeds max_materialize_bytes ({limit})")
        return TensorDict(
            {key: self._read_tensor(ref) for key, ref in self._fields.items()}, batch_size=[self.batch_size]
        )

    def release(self) -> None:
        """Delete blocks owned by this batch after its last consumer; do not delete borrowed blocks."""
        _delete_blocks(self._namespace, self._owned)
