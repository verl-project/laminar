# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Make ``import laminar`` and test helpers work without an editable install."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
_SRC = _TESTS.parent / "src"
for _path in (_SRC, _TESTS):
    _resolved = str(_path)
    if _resolved not in sys.path:
        sys.path.insert(0, _resolved)


@pytest.fixture
def reset_tensor_storage(monkeypatch):
    from laminar.data import _storage

    monkeypatch.setattr(_storage, "_runtime", None)
    monkeypatch.setattr(_storage, "_config", None)


@pytest.fixture
def tensor_storage(tmp_path, reset_tensor_storage, monkeypatch):
    import json

    from laminar.data import initialize_storage

    config = {
        "namespace": "test-job",
        "write_store": "file",
        "stores": {"file": {"backend": "file", "root": str(tmp_path)}},
    }
    monkeypatch.setenv("LAMINAR_TENSOR_STORE", json.dumps(config))
    initialize_storage()
    return config
