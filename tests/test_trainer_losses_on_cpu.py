# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check the response objectives against hand-computed token losses and gradients."""

import math

import pytest
import torch
from tensordict import TensorDict

from laminar.trainer.losses import compute_loss


def test_cross_entropy_masks_padding_and_sums_in_float32():
    logprobs = torch.tensor([[-1.0, -2.0, -math.inf]], dtype=torch.float16, requires_grad=True)
    batch = TensorDict(
        {"response_mask": torch.tensor([[1, 1, 0]]), "weights": torch.tensor([[0.5, 2.0, math.nan]])},
        batch_size=[1],
    )
    loss, count, metrics = compute_loss(logprobs, batch, "cross_entropy")
    assert count == 2
    assert loss.dtype == torch.float32
    assert metrics["loss"].item() == loss.item() == 4.5
    loss.backward()
    torch.testing.assert_close(logprobs.grad, torch.tensor([[-0.5, -2.0, 0.0]], dtype=torch.float16))


def test_ppo_asymmetric_clipping_dual_clip_and_rollout_weights():
    ratios = torch.tensor([[1.5, 0.4, 5.0], [1.1, 0.85, 1.0]])
    logprobs = (ratios.log() - 3).requires_grad_()
    batch = TensorDict(
        {
            "response_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
            "old_log_probs": torch.full_like(logprobs, -3.0, requires_grad=True),
            "advantages": torch.tensor([[2.0, -2.0, -1.0], [2.0, 1.0, 1.0]]),
            "rollout_is_weights": torch.tensor([[1.0, 2.0, 0.5], [3.0, 1.0, 1.0]]),
        },
        batch_size=[2],
    )
    loss, count, metrics = compute_loss(logprobs, batch, "ppo", clip_ratio_low=0.1, clip_ratio_high=0.25)
    assert count == 5
    # Positive upper clip, negative lower clip and negative dual clip saturate the first row.
    assert loss.item() == pytest.approx(-2 * 1.25 + 2 * 0.9 * 2 + 3 * 0.5 - 2 * 1.1 * 3 - 0.85)
    assert metrics["actor/pg_clipfrac"] == 2
    assert metrics["actor/pg_clipfrac_lower"] == 1
    torch.testing.assert_close(metrics["actor/ppo_kl"], -ratios.log().sum())
    assert all(not metric.requires_grad for metric in metrics.values())
    loss.backward()
    assert batch["old_log_probs"].grad is None
    torch.testing.assert_close(logprobs.grad, torch.tensor([[0.0, 0.0, 0.0], [-6.6, -0.85, 0.0]]))


def test_gspo_sequence_ratio_has_token_local_gradient():
    # The first row has geometric mean ratio 1 with two distinct advantages.
    # The second row clips positive advantages using the SWE recipe's threshold.
    ratios = torch.tensor([[2.5, math.nan, 0.4], [4.0, 0.0, 0.0]])
    logprobs = (ratios.log() - 3).requires_grad_()
    batch = TensorDict(
        {
            "response_mask": torch.tensor([[1, 0, 1], [1, 0, 0]]),
            "old_log_probs": torch.full_like(logprobs, -3.0),
            "advantages": torch.tensor([[2.0, math.nan, -1.0], [2.0, 0.0, 0.0]]),
            "rollout_is_weights": torch.tensor([[1.0, math.nan, 3.0], [1.0, 0.0, 0.0]]),
        },
        batch_size=[2],
    )
    loss, count, metrics = compute_loss(
        logprobs, batch, "gspo", clip_ratio_low=4e-4, clip_ratio_high=4e-4, clip_ratio_c=10.0
    )
    assert count == 3
    assert loss.item() == pytest.approx(-2 + 3 - 2 * 1.0004)
    assert metrics["actor/pg_clipfrac"] == 1
    assert metrics["actor/pg_clipfrac_lower"] == 0
    assert metrics["actor/ppo_kl"].item() == pytest.approx(-math.log(4))
    loss.backward()
    torch.testing.assert_close(logprobs.grad, torch.tensor([[-2.0, 0.0, 3.0], [0.0, 0.0, 0.0]]))


@pytest.mark.parametrize("loss_fn", ["cross_entropy", "ppo", "gspo"])
def test_unequal_micro_batches_and_empty_mask_are_additive(loss_fn):
    logprobs = torch.tensor([[-0.5, -0.4], [-0.6, -0.4], [-math.inf, -math.inf]], requires_grad=True)
    batch = TensorDict(
        {
            "response_mask": torch.tensor([[1, 1], [1, 0], [0, 0]]),
            "old_log_probs": torch.full_like(logprobs, -0.5),
            "advantages": torch.tensor([[1.0, 0.5], [-2.0, 0.0], [0.0, 0.0]]),
        },
        batch_size=[3],
    )
    loss, count, metrics = compute_loss(logprobs, batch, loss_fn)
    results = [compute_loss(logprobs[i : i + 1], batch[i : i + 1], loss_fn) for i in range(3)]
    assert [tokens.item() for _, tokens, _ in results] == [2, 1, 0]
    assert results[-1][0].item() == 0.0
    for name in metrics:
        torch.testing.assert_close(sum(part[name] for _, _, part in results), metrics[name])
    grad = torch.autograd.grad(loss / count, logprobs)[0]
    for part_loss, _, _ in results:
        (part_loss / count).backward()
    torch.testing.assert_close(logprobs.grad, grad)


def test_loss_rejects_implicit_broadcast_and_invalid_options():
    logprobs = torch.zeros(2, 3)
    batch = TensorDict(
        {"response_mask": torch.ones(2, 3), "old_log_probs": logprobs, "advantages": torch.ones(2, 1)}, batch_size=[2]
    )
    with pytest.raises(ValueError, match="advantages"):
        compute_loss(logprobs, batch, "ppo")
    batch["advantages"] = torch.ones_like(logprobs)
    with pytest.raises(ValueError, match="clip_ratio_c"):
        compute_loss(logprobs, batch, "ppo", clip_ratio_c=1)
    with pytest.raises(ValueError, match="Unsupported loss_fn"):
        compute_loss(logprobs, batch, "invalid")


@pytest.mark.parametrize("value", [math.nan, math.inf, 0.5, -1])
def test_loss_rejects_nonbinary_response_mask(value):
    batch = TensorDict({"response_mask": torch.tensor([[1.0, value]])}, batch_size=[1])
    with pytest.raises(ValueError, match="response_mask"):
        compute_loss(torch.zeros(1, 2), batch, "cross_entropy")


@pytest.mark.parametrize("loss_fn", ["cross_entropy", "ppo", "gspo"])
def test_invalid_clip_options_cannot_hide_behind_defaults_or_overrides(loss_fn):
    logprobs = torch.zeros(1, 1)
    batch = TensorDict(
        {"response_mask": torch.ones(1, 1), "old_log_probs": logprobs, "advantages": torch.ones(1, 1)}, batch_size=[1]
    )
    with pytest.raises(ValueError, match="clip_ratio"):
        compute_loss(logprobs, batch, loss_fn, clip_ratio=math.nan, clip_ratio_low=0.1, clip_ratio_high=0.2)
    with pytest.raises(ValueError, match="clip_ratio_c"):
        compute_loss(logprobs, batch, loss_fn, clip_ratio_c=0.5)
