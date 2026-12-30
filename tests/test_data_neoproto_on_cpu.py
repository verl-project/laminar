# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Storage and metadata tests for Trainer Service requests and results."""

import json
import pickle

import pytest
import torch
from tensordict import TensorDict

from laminar.data import NeoProto, NeoTensorDict, initialize_storage
from laminar.data._storage import _FileKV


def test_transport_is_metadata_only(tensor_storage, tmp_path):
    data = torch.arange(4 * 4096).reshape(4, -1)[:, 1::2]
    batch = NeoTensorDict.from_tensordict(TensorDict({"tokens": data}, [4]))
    assert isinstance(batch, NeoProto)
    original = data.clone()
    data.zero_()
    wire, message = json.dumps(batch.to_meta()), pickle.dumps(batch)
    assert len(wire) < 512 and str(tmp_path) not in wire
    assert len(message) < 512 and bytes(tmp_path) not in message
    for received in (NeoTensorDict.from_meta(json.loads(wire)), pickle.loads(message)):
        result = received.materialize()
        assert result.batch_size == torch.Size([4])
        torch.testing.assert_close(result["tokens"], original)
        result["tokens"].zero_()
        torch.testing.assert_close(received.to_local()["tokens"], original)
    received.delete_data()
    with pytest.raises(FileNotFoundError):
        batch.to_local()


def test_slice_and_join_fetch_only_intersecting_blocks(reset_tensor_storage, tmp_path, monkeypatch):
    initialize_storage(
        {
            "namespace": "rows",
            "write_store": "a",
            "chunk_bytes": 16,
            "stores": {name: {"backend": "file", "root": str(tmp_path / name)} for name in ("a", "b")},
        }
    )
    original = torch.arange(8, dtype=torch.int64)
    td = NeoTensorDict.from_tensordict(TensorDict({"x": original}, [8]))
    assert len(td["x"].spans) == 4
    # Simulate another writer by moving a test block and changing its destination.
    meta = td.to_meta()
    span = meta["fields"]["x"]["spans"][1]
    key = span["key"]
    (tmp_path / "a" / "rows" / key).rename(tmp_path / "b" / "rows" / key)
    span["store_id"] = "b"
    decoded = NeoTensorDict.from_meta(meta)
    reads = []
    read = _FileKV.get

    def observe(store, key):
        reads.append((store.root.parent.name, key))
        return read(store, key)

    monkeypatch.setattr(_FileKV, "get", observe)
    combined = NeoTensorDict.cat([decoded[2:4], decoded[1:3], decoded[2:3]])
    empty = decoded[6:2]
    assert combined.field_meta("x") == ((5,), torch.int64)
    assert empty.to_local()["x"].shape == (0,)
    assert not reads
    torch.testing.assert_close(combined.to_local()["x"], original[[2, 3, 1, 2, 2]])
    assert len(reads) == 2 and set(store for store, _ in reads) == {"a", "b"}
    combined.delete_data()
    assert sum(1 for _ in tmp_path.glob("*/rows/*")) == 2
    with pytest.raises(FileNotFoundError):
        decoded.to_local()
    decoded.delete_data()
    decoded.delete_data()
    assert not any(tmp_path.glob("*/rows/*"))


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.bfloat16, torch.float32, torch.complex64])
def test_supported_dtypes_and_empty_tensor(tensor_storage, dtype):
    values = torch.arange(12).reshape(3, 4).to(dtype)
    for data in (values, values[:0], values[:, :0]):
        stored = NeoTensorDict.from_tensordict(TensorDict({"x": data}, [len(data)]))
        torch.testing.assert_close(stored.to_local()["x"], data)
        stored.delete_data()


def test_invalid_batches_and_refs(tensor_storage):
    empty = NeoTensorDict(3)
    assert empty.to_local().batch_size == torch.Size([3])
    real = NeoTensorDict.from_tensordict(TensorDict({"ids": torch.arange(2)}, [2]))
    with pytest.raises(ValueError, match="rows"):
        empty["x"] = real["ids"]
    with pytest.raises(TypeError, match="reference"):
        real["ids"] = torch.arange(2)
    with pytest.raises(TypeError, match="contiguous"):
        real[::2]
    with pytest.raises(ValueError, match="fields"):
        NeoTensorDict.cat([empty, real])
    for patch, error in [
        ({"version": 99}, "metadata"),
        ({"namespace": "wrong"}, "namespace"),
        ({"root": "/tmp"}, "metadata"),
    ]:
        with pytest.raises(ValueError, match=error):
            NeoTensorDict.from_meta({**real.to_meta(), **patch})
    meta = real.to_meta()
    meta["fields"]["ids"]["spans"][0]["store_id"] = "unconfigured"
    with pytest.raises(ValueError, match="Unknown tensor store"):
        NeoTensorDict.from_meta(meta)
    real.delete_data()


@pytest.mark.parametrize("key", ["../outside", "/tmp/foo", "a" * 33, "g" * 32, 0])
def test_metadata_cannot_choose_file_paths(tensor_storage, key):
    with pytest.raises(ValueError, match="key"):
        NeoTensorDict.from_meta(
            {
                "version": 1,
                "namespace": "test-job",
                "batch_size": 1,
                "fields": {
                    "x": {
                        "dtype": "float32",
                        "shape": [1],
                        "spans": [
                            {"store_id": "file", "key": key, "start": 0, "stop": 1, "block_rows": 1},
                        ],
                    }
                },
            }
        )


def test_symlink_rejected(tensor_storage, tmp_path):
    batch = NeoTensorDict.from_tensordict(TensorDict({"x": torch.eye(2)}, [2]))
    path = next((tmp_path / "test-job").iterdir())
    outside = path.rename(tmp_path / "outside")
    path.symlink_to(outside)
    with pytest.raises(OSError):
        batch.to_local()
    batch.delete_data()
    assert outside.is_file()


def test_partial_write_cleanup(tensor_storage, tmp_path, monkeypatch):
    calls = 0
    put = _FileKV.put

    def fail_write(store, key, data):
        nonlocal calls
        calls += 1
        put(store, key, data)
        if calls == 2:
            raise OSError("Ambiguous write failure")

    monkeypatch.setattr(_FileKV, "put", fail_write)
    with pytest.raises(OSError, match="Ambiguous"):
        NeoTensorDict.from_tensordict(TensorDict({"x": torch.arange(2), "y": torch.arange(2)}, [2]))
    assert not list((tmp_path / "test-job").iterdir())


def test_initialization_is_explicit_and_immutable(reset_tensor_storage, monkeypatch, tmp_path):
    monkeypatch.delenv("LAMINAR_TENSOR_STORE", raising=False)
    with pytest.raises(RuntimeError, match="not initialized"):
        NeoTensorDict(1)
    with pytest.raises(RuntimeError, match="LAMINAR_TENSOR_STORE"):
        initialize_storage()
    config = {"namespace": "data", "write_store": "a", "stores": {"a": {"backend": "file", "root": str(tmp_path)}}}
    initialize_storage(config)
    initialize_storage(config)
    with pytest.raises(RuntimeError, match="different configuration"):
        initialize_storage({**config, "namespace": "other"})


def test_strided_singleton_chunk(tensor_storage):
    data = torch.arange(4)[::2][1:]
    assert data.stride() == (2,)
    batch = NeoTensorDict.from_tensordict(TensorDict({"x": data}, [1]))
    torch.testing.assert_close(batch.to_local()["x"], data)
    batch.delete_data()


def test_materialization_limit_before_payload_io(tensor_storage, monkeypatch):
    batch = NeoTensorDict.from_tensordict(TensorDict({"x": torch.arange(4)}, [4]))
    from dataclasses import replace

    from laminar.data import _storage

    monkeypatch.setattr(_storage, "_runtime", replace(_storage.runtime(), max_materialize_bytes=16))
    monkeypatch.setattr(_FileKV, "get", lambda *_: pytest.fail("materialization can be rejected from metadata"))
    with pytest.raises(ValueError, match="exceeds max_materialize_bytes"):
        batch.to_local()
    batch.delete_data()
