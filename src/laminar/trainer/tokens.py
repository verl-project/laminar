# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Align Laminar's padded response window with causal GPT predictions."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import Tensor


def binary_mask(value: Tensor, name: str) -> Tensor:
    """Convert a validated 0/1 mask to bool. In particular, NaN must never select a token."""
    if value.dtype == torch.bool:
        return value
    if value.is_complex() or ((value != 0) & (value != 1)).any():
        raise ValueError(f"{name} must contain only 0 or 1")
    return value.bool()


def validate_tokens(batch: TensorDict) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Validate the dense layout and return the masks and offsets used for compaction."""
    ids, actions = batch["input_ids"], batch["response_mask"]
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must be a [batch, sequence] integer tensor")
    rows, width = ids.shape
    if actions.ndim != 2 or actions.size(0) != rows or not 0 < actions.size(1) <= width:
        raise ValueError("response_mask must be [batch, response_length] with 0 < response_length <= sequence length")
    present = batch.get("attention_mask", None)
    if present is None:
        present = torch.ones_like(ids, dtype=torch.bool)
    elif present.shape != ids.shape:
        raise ValueError("attention_mask must match input_ids")
    else:
        present = binary_mask(present, "attention_mask")

    ordinal = present.cumsum(dim=1)
    position_ids = batch.get("position_ids", None)
    if position_ids is not None:
        if position_ids.shape != ids.shape or position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("position_ids must match input_ids shape and use int32 or int64")
        # Dense Megatron RoPE and YaRN derive positions from sequence length, ignoring offsets.
        if (present & (position_ids != ordinal - 1)).any():
            raise ValueError("Dense training requires consecutive position_ids starting at zero on real tokens")

    # The logit *before* a token scores that token, including the first reply.
    start = width - actions.size(1)
    indices = ordinal[:, start:] - 2
    valid = present[:, start:] & (indices >= 0)
    if (binary_mask(actions, "response_mask") & ~valid).any():
        raise ValueError("response_mask selects padding or a token without causal context")
    return present, ordinal, indices.masked_fill(~valid, 0), valid


def prepare_tokens(
    batch: TensorDict,
    multiple: int,
    *,
    layout: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    trim_padding: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return compact tokens, positions, next-token labels, response indices and validity.

    The last R columns of input_ids are the response window. attention_mask
    marks real tokens, whereas response_mask selects actions for the loss.
    Tool observations remain in the context and receive log probabilities.
    """
    if multiple < 1:
        raise ValueError("multiple must be positive")
    present, ordinal, indices, valid = validate_tokens(batch) if layout is None else layout
    ids = batch["input_ids"]
    rows, width = ids.shape

    # Stable partition. The kth real token goes to k-1, and padding is moved
    # behind the real tokens. Every scatter destination is unique.
    padding_offset = torch.arange(width, device=ids.device) - ordinal
    destination = torch.where(present, ordinal - 1, ordinal[:, -1:] + padding_offset)
    padded_width = (width + multiple - 1) // multiple * multiple
    model_width = padded_width
    if trim_padding:
        # Keep one aligned block even when every row is padding. The response window stays unchanged.
        length = max(1, int(ordinal[:, -1].max()))
        model_width = (length + multiple - 1) // multiple * multiple

    def compact(values: Tensor) -> Tensor:
        output = ids.new_zeros((rows, padded_width), dtype=torch.long)
        output.scatter_(1, destination, values.long().masked_fill(~present, 0))
        return output[:, :model_width].contiguous()

    tokens = compact(ids)
    positions = compact(ordinal - 1)
    labels = torch.zeros_like(tokens)
    labels[:, :-1] = tokens[:, 1:]
    return tokens, positions, labels, indices, valid
