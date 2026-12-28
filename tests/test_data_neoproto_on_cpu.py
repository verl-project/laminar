# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Storage and metadata tests for Trainer Service requests and results."""

import json
import pickle

import pytest
import torch
from tensordict import TensorDict

from laminar.data import FileStorage, NeoProto, NeoTensorDict


def test_transport_is_metadata_only(tmp_path):
    storage = FileStorage(tmp_path / "mount")
    data = torch.arange(4 * 4096).reshape(4, -1)[:, 1::2]
    batch = NeoTensorDict.from_tensordict(TensorDict({"tokens": data}, [4]), storage)
    assert isinstance(batch, NeoProto)
    original = data.clone()
    data.zero_()

    # HTTP and torch.distributed.broadcast_object_list both transmit references alone.
    wire = json.dumps(batch.to_meta())
    assert len(wire) < 512 and str(storage.root) not in wire
    message = pickle.dumps(batch)
    assert len(message) < 512 and bytes(storage.root) not in message
    for received in (NeoTensorDict.from_meta(json.loads(wire)), pickle.loads(message)):
        with pytest.raises(ValueError, match="storage"):
            received.to_local()
        result = received.materialize(storage)
        assert result.batch_size == torch.Size([4])
        torch.testing.assert_close(result["tokens"], original)
        result["tokens"].zero_()
        torch.testing.assert_close(received.to_local(storage)["tokens"], original)


def test_slice_and_join_forward_results_without_storage_read(tmp_path, monkeypatch):
    storage = FileStorage(tmp_path)
    ids = torch.arange(8)
    probs = torch.randn(8, 16, requires_grad=True)
    batch = NeoTensorDict.from_tensordict(TensorDict({"ids": ids}, [8]), storage)
    outputs = [
        NeoTensorDict.from_tensordict(TensorDict({"logprobs": piece}, [len(piece)]), storage)
        for piece in probs.split([2, 4, 2])
    ]

    with monkeypatch.context() as patch:
        patch.setattr(storage, "get", lambda ref: pytest.fail("Unexpected tensor read"))
        combined = NeoTensorDict.cat(outputs)
        batch["old_log_probs"] = combined["logprobs"]
        mini_batch = batch[1:-1][1:5]
        assert len(mini_batch) == 4
        reordered = NeoTensorDict.cat([batch[-3:], batch[:3]])
        assert "old_log_probs" in reordered
        assert set(reordered.keys()) == {"ids", "old_log_probs"}

    local = NeoTensorDict.from_meta(mini_batch.to_meta(), storage).to_local()
    assert not local["old_log_probs"].requires_grad
    torch.testing.assert_close(local["ids"], ids[2:6])
    torch.testing.assert_close(local["old_log_probs"], probs[2:6])
    torch.testing.assert_close(reordered.to_local()["old_log_probs"], probs[[5, 6, 7, 0, 1, 2]])
    assert batch[6:2].to_local()["old_log_probs"].shape == (0, 16)

    batch.release()
    combined.release()
    assert not list(tmp_path.iterdir())


def test_invalid_batches_and_refs(tmp_path):
    storage = FileStorage(tmp_path)
    empty = NeoTensorDict(3, storage)
    assert empty.to_local().batch_size == torch.Size([3])
    real = NeoTensorDict.from_tensordict(TensorDict({"ids": torch.arange(2)}, [2]), storage)
    with pytest.raises(ValueError, match="rows"):
        empty["x"] = real["ids"]
    with pytest.raises(TypeError, match="reference"):
        real["ids"] = torch.arange(2)
    with pytest.raises(TypeError, match="contiguous"):
        real[::2]
    with pytest.raises(ValueError, match="fields"):
        NeoTensorDict.cat([empty, real])
    with pytest.raises(ValueError, match="roots"):
        NeoTensorDict.cat([real, NeoTensorDict.from_meta(real.to_meta(), FileStorage(tmp_path / "other"))])
    with pytest.raises(ValueError, match="metadata"):
        NeoTensorDict.from_meta({**real.to_meta(), "root": "/tmp"})
    meta = real.to_meta()
    meta["batch_size"] = 200
    meta["fields"]["ids"][0]["stop"] = 200
    with pytest.raises(ValueError, match="exceeds"):
        NeoTensorDict.from_meta(meta, storage).to_local()


@pytest.mark.parametrize("key", ["../outside", "/tmp/foo", "a" * 33, "g" * 32, 0])
def test_metadata_cannot_choose_file_paths(key):
    with pytest.raises(ValueError, match="key"):
        NeoTensorDict.from_meta({"batch_size": 1, "fields": {"x": [{"key": key, "start": 0, "stop": 1}]}})


def test_symlink_rejected(tmp_path):
    storage = FileStorage(tmp_path / "store")
    ref = storage.put(torch.eye(2))
    path = next(storage.root.iterdir())
    outside = path.rename(tmp_path / "outside")
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink"):
        storage.get(ref)
    assert outside.is_file()


def test_partial_write_cleanup(tmp_path, monkeypatch):
    def fail_write(*args):
        raise OSError("Storage full")

    monkeypatch.setattr(torch, "save", fail_write)
    with pytest.raises(OSError, match="Storage full"):
        NeoTensorDict.from_tensordict(TensorDict({"tokens": torch.arange(2)}, [2]), FileStorage(tmp_path))
    assert not list(tmp_path.iterdir())
