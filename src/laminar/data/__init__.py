# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Shared data types and storage for reference-backed tensors."""

from .neoproto import FileStorage, NeoProto, NeoTensorDict, TensorRef

__all__ = ["FileStorage", "NeoProto", "NeoTensorDict", "TensorRef"]
