# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Response-token objectives shared by the standalone trainers."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import Tensor

from .tokens import binary_mask
from .validation import validate_options


def compute_loss(
    logprobs: Tensor,
    batch: TensorDict,
    loss_fn: str,
    *,
    clip_ratio: float = 0.2,
    clip_ratio_low: float | None = None,
    clip_ratio_high: float | None = None,
    clip_ratio_c: float = 3.0,
) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Return the loss sum, valid token count and detached metric sums.

    All inputs have shape [batch, response_length]. The response_mask selects
    valid tokens. Cross entropy optionally uses weights. PPO and GSPO use
    old_log_probs, advantages and optional rollout_is_weights.
    The lower and upper clip widths default to clip_ratio. Only PPO uses
    clip_ratio_c as the dual-clip bound for negative advantages.

    Normalize once over all micro-batches and DP ranks at the update boundary.
    A local micro-batch with no valid actions contributes zero to both sums.
    """
    if logprobs.ndim != 2 or not logprobs.is_floating_point():
        raise ValueError("logprobs must be a floating-point [batch, response_length] tensor")
    validate_options(
        loss_fn,
        {
            "clip_ratio": clip_ratio,
            "clip_ratio_low": clip_ratio_low,
            "clip_ratio_high": clip_ratio_high,
            "clip_ratio_c": clip_ratio_c,
        },
    )

    def field(name: str) -> Tensor:
        value = batch[name]
        if value.shape != logprobs.shape:
            raise ValueError(f"{name} must match logprobs shape {tuple(logprobs.shape)}, got {tuple(value.shape)}")
        return value.detach()

    mask = binary_mask(field("response_mask"), "response_mask")
    count = mask.sum()
    # Mask before exponentiation so non-finite padding cannot affect valid tokens or gradients.
    logprobs = logprobs.masked_fill(~mask, 0)
    if logprobs.dtype in (torch.float16, torch.bfloat16):
        logprobs = logprobs.float()
    metrics = {}
    if loss_fn == "cross_entropy":
        terms = -logprobs
        weight_key = "weights"
    elif loss_fn in ("ppo", "gspo"):
        low = clip_ratio if clip_ratio_low is None else clip_ratio_low
        high = clip_ratio if clip_ratio_high is None else clip_ratio_high
        advantages = field("advantages").masked_fill(~mask, 0)
        delta = logprobs - field("old_log_probs").masked_fill(~mask, 0)
        if loss_fn == "ppo":
            delta = delta.clamp(-20, 20)
            ratio = delta.exp()
        else:
            # GSPO uses one ratio per sequence, with the gradient of each token's own logprob.
            length = mask.sum(dim=-1, keepdim=True).clamp_min(1)
            mean_delta = delta.detach().sum(dim=-1, keepdim=True) / length
            ratio = (logprobs - logprobs.detach() + mean_delta).clamp_max(10).exp()

        raw = -advantages * ratio
        clipped = -advantages * ratio.clamp(1 - low, 1 + high)
        terms = torch.maximum(raw, clipped)
        metrics["actor/ppo_kl"] = -delta.detach().sum()
        metrics["actor/pg_clipfrac"] = (clipped > raw).sum(dtype=logprobs.dtype)
        metrics["actor/pg_clipfrac_lower"] = logprobs.new_zeros(())
        if loss_fn == "ppo":
            bound = -advantages * clip_ratio_c
            negative = advantages < 0
            metrics["actor/pg_clipfrac_lower"] = (negative & (terms > bound)).sum(dtype=logprobs.dtype)
            terms = torch.where(negative, torch.minimum(bound, terms), terms)
        weight_key = "rollout_is_weights"
    else:
        raise ValueError(f"Unsupported loss_fn: {loss_fn!r}")

    if weight_key in batch:
        terms = terms * field(weight_key).masked_fill(~mask, 0)
    loss_sum = terms.sum()
    metrics["loss"] = loss_sum.detach()
    return loss_sum, count, metrics
