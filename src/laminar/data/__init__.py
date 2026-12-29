# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared data types and storage for reference-backed tensors."""

from ._storage import initialize_storage
from .neoproto import NeoProto, NeoTensorDict, TensorRef

__all__ = ["NeoProto", "NeoTensorDict", "TensorRef", "initialize_storage"]
