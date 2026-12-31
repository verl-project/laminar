# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Validate scalar options at submission and tensor inputs before model execution."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensordict import TensorDict


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_options(loss_fn: str, kwargs: dict) -> None:
    if loss_fn not in ("cross_entropy", "ppo", "gspo"):
        raise ValueError(f"Unsupported loss_fn: {loss_fn!r}")
    for name, value in kwargs.items():
        if name not in ("temperature", "clip_ratio", "clip_ratio_low", "clip_ratio_high", "clip_ratio_c"):
            raise ValueError(f"Unsupported loss option: {name}")
        if value is None and name in ("clip_ratio_low", "clip_ratio_high"):
            continue
        if not _finite(value):
            raise ValueError(f"{name} must be a finite number")
        if name == "temperature" and value <= 0:
            raise ValueError("temperature must be positive")
        if name == "clip_ratio_c" and value <= 1:
            raise ValueError("clip_ratio_c must be greater than 1")
        if value < 0:
            raise ValueError(f"{name} must be nonnegative")


def validate_optim_params(optim_params: dict | None) -> None:
    if not optim_params:
        return
    if optim_params.keys() - {"lr"}:
        raise ValueError("Only lr can be overridden per optimizer update")
    if not _finite(optim_params["lr"]) or optim_params["lr"] < 0:
        raise ValueError("lr must be finite and nonnegative")


def validate_batch(batch: TensorDict, loss_fn: str):
    """Check the loss inputs on every pipeline stage and return the token layout."""
    import torch

    from .tokens import validate_tokens

    policy = loss_fn in ("ppo", "gspo")
    required = ("old_log_probs", "advantages") if policy else ()
    for name in ("input_ids", "response_mask", *required):
        if name not in batch:
            raise ValueError(f"{loss_fn} requires {name}")
    weight = "rollout_is_weights" if policy else "weights"
    for name in (*required, weight):
        if name in batch:
            field = batch[name]
            if field.shape != batch["response_mask"].shape:
                raise ValueError(f"{name} must match response_mask shape")
            if field.is_complex() or (name in required and field.dtype == torch.bool):
                raise ValueError(f"Unsupported {name} dtype: {field.dtype}")
    return validate_tokens(batch)
