# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Worker entry points for the Megatron backend."""

from .setup import add_arguments, build_engine

__all__ = ["add_arguments", "build_engine"]
