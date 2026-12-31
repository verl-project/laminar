# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exercise MegatronEngine with a single-rank schedule and a trainable bigram policy."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from tensordict import TensorDict

from laminar.trainer.backends.megatron import engine as engine_module
from laminar.trainer.backends.megatron.engine import MegatronEngine
from laminar.trainer.backends.megatron.setup import MegatronConfig, MegatronState


class _Bigram(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(16).reshape(4, 4).float().sin())

    def zero_grad_buffer(self):
        self.zero_grad()

    def forward(self, tokens, positions, attention_mask, runtime_gather_output):
        assert torch.is_grad_enabled() == self.training
        return self.table[tokens]


class _Optimizer(torch.optim.SGD):
    def step(self):
        super().step()
        return True, None, 0


@pytest.fixture
def engine(monkeypatch):
    model = _Bigram()
    state = MegatronState(MegatronConfig("hf", "ckpt", lr=0.01), [model], _Optimizer(model.parameters(), lr=0.01))
    cfg = SimpleNamespace()
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 1)
    ps = SimpleNamespace(
        get_data_parallel_rank=group.rank,
        get_data_parallel_world_size=group.size,
        get_context_parallel_group=lambda: group,
        get_tensor_model_parallel_group=lambda: group,
        is_pipeline_last_stage=lambda: True,
    )

    def schedule(forward_step_func, data_iterator, model, num_microbatches, forward_only, **kwargs):
        count = 0
        for _ in range(num_microbatches):
            logits, loss_fn = forward_step_func(data_iterator, model[0])
            loss, n, _ = loss_fn(logits)
            if not forward_only:
                loss.backward()
                count += n
        if not forward_only:
            cfg.finalize_model_grads_func(model, count)

    def ce(logits, labels, tp_group):
        return F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")

    def finalize(chunks, tokens):
        chunks[0].table.grad.div_(tokens)

    modules = {
        "megatron.core": SimpleNamespace(parallel_state=ps),
        "megatron.core.pipeline_parallel.schedules": SimpleNamespace(get_forward_backward_func=lambda: schedule),
        "megatron.core.utils": SimpleNamespace(get_model_config=lambda model: cfg),
        "megatron.core.tensor_parallel": SimpleNamespace(vocab_parallel_cross_entropy=ce),
        "megatron.core.distributed": SimpleNamespace(finalize_model_grads=finalize),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    return MegatronEngine(state)


def test_forward_only_and_accumulation_across_megatron_schedules(engine):
    state = engine.state
    model = state.model[0]
    ids = torch.tensor([[0, 1, 2, 3], [2, 3, 1, 0]])
    mask = torch.tensor([[1, 0, 0], [1, 1, 1]], dtype=torch.bool)
    batch = TensorDict({"input_ids": ids, "response_mask": mask}, batch_size=[2])
    first, second = batch.split(1)
    before = model.table.detach().clone().requires_grad_()
    expected = before.log_softmax(-1)[ids[:, :-1], ids[:, 1:]]
    (grad,) = torch.autograd.grad(-expected[mask].mean(), before)

    engine.run(iter([first]), 1, "cross_entropy", forward_only=False)
    partial = model.table.grad.clone()
    output, metrics = engine.run(iter([first, second]), 2, "cross_entropy", forward_only=True)
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(model.table.grad, partial)
    assert metrics["tokens"] == 4
    engine.run(iter([second]), 1, "cross_entropy", forward_only=False)
    assert engine.step({"lr": 0.25})["lr"] == 0.25
    torch.testing.assert_close(model.table, before - 0.25 * grad)
    assert model.table.grad is None

    reference = model.table.detach().clone().requires_grad_()
    (next_grad,) = torch.autograd.grad(-reference.log_softmax(-1)[0, 1], reference)
    engine.run(iter([first]), 1, "cross_entropy", forward_only=False)
    assert engine.step()["lr"] == 0.01
    torch.testing.assert_close(model.table, reference - 0.01 * next_grad)
    assert state.optimizer_steps == 2


def test_temperature_division_in_fp32_and_different_microbatch_widths(engine):
    model = engine.state.model[0].to(dtype=torch.bfloat16)
    widths = []
    model.register_forward_pre_hook(lambda _, args: widths.append(args[0].size(1)))
    batch = TensorDict(
        {
            "input_ids": torch.tensor([[0, 1, 2, 3], [1, 2, 0, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]),
            "response_mask": torch.tensor([[1, 1, 1], [1, 0, 0]]),
        },
        batch_size=[2],
    )
    output, metrics = engine.run(iter(batch.split(1)), 2, "cross_entropy", forward_only=True, temperature=0.7)
    assert widths == [4, 2]
    expected = (model.table.detach().float() / 0.7).log_softmax(-1)
    expected = expected[batch["input_ids"][:, :-1], batch["input_ids"][:, 1:]]
    torch.testing.assert_close(output, expected.masked_fill(~batch["response_mask"].bool(), 0))
    assert metrics["tokens"] == 4


def test_cp_delegates_model_inputs_without_slicing_response_indices(engine, monkeypatch):
    cp = engine.cp_group = SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    selected = {
        "tokens": torch.tensor([[0, 3]]),
        "position_ids": torch.tensor([[0, 3]]),
        "labels": torch.tensor([[1, 0]]),
    }
    partition = Mock(return_value=selected)
    monkeypatch.setattr(sys.modules["megatron.core.utils"], "get_batch_on_this_cp_rank", partition, raising=False)
    full_scores = engine.state.model[0].table.detach().log_softmax(-1)[[0, 1, 2, 3], [1, 2, 3, 0]].unsqueeze(0)
    gather = Mock(return_value=full_scores)
    monkeypatch.setattr(engine_module, "_cp_logprobs", gather)
    batch = TensorDict({"input_ids": torch.tensor([[0, 1, 2, 3]]), "response_mask": torch.ones(1, 3)}, [1])

    output, metrics = engine.compute(batch, "cross_entropy", forward_only=True)

    partition.assert_called_once()
    (model_inputs,), kwargs = partition.call_args
    assert kwargs == {"is_hybrid_cp": False, "cp_group": cp}
    assert model_inputs.keys() == {"tokens", "position_ids", "labels"}
    torch.testing.assert_close(model_inputs["tokens"], batch["input_ids"])
    torch.testing.assert_close(model_inputs["position_ids"], torch.arange(4).unsqueeze(0))
    torch.testing.assert_close(model_inputs["labels"], torch.tensor([[1, 2, 3, 0]]))
    gather.assert_called_once()
    torch.testing.assert_close(gather.call_args.args[0], full_scores[:, [0, 3]])
    torch.testing.assert_close(output, full_scores[:, :3])
    assert metrics["tokens"] == 3


def test_policy_accepts_integer_advantages_and_boolean_weights(engine):
    batch = TensorDict(
        {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "response_mask": torch.ones(1, 2),
            "advantages": torch.tensor([[-1, 1]]),
            "old_log_probs": torch.zeros(1, 2),
            "rollout_is_weights": torch.tensor([[True, False]]),
        },
        [1],
    )
    output, metrics = engine.compute(batch, "ppo", forward_only=True)
    assert output.shape == (1, 2) and metrics["tokens"] == 2
    batch["advantages"] = torch.ones(1, 3)
    with pytest.raises(ValueError, match="advantages must match response_mask"):
        engine.compute(batch, "ppo", forward_only=True)


def test_metrics_only_step_does_not_concatenate_outputs(engine, monkeypatch):
    batch = TensorDict({"input_ids": torch.tensor([[0, 1, 2]]), "response_mask": torch.ones(1, 2)}, batch_size=[1])
    monkeypatch.setattr(torch, "cat", Mock(side_effect=AssertionError("unexpected logprob concatenation")))
    output, metrics = engine.compute(batch, "cross_entropy", forward_only=False, return_logprobs=False)
    assert output is None and metrics["tokens"] == 2 and metrics["loss"] > 0
    assert engine.state.model[0].table.grad is not None


@pytest.mark.parametrize(
    ("loss_fn", "kwargs", "message"),
    [
        ("invalid", {}, "loss_fn"),
        ("ppo", {}, "old_log_probs|advantages"),
        ("gspo", {"clip_ratio_low": -1}, "clip_ratio_low"),
        ("cross_entropy", {"typo": 1}, "typo"),
        ("cross_entropy", {"temperature": 0}, "temperature"),
    ],
)
def test_invalid_request_fails_before_schedule(engine, loss_fn, kwargs, message):
    engine.schedule = Mock(side_effect=AssertionError("entered model schedule"))
    batch = TensorDict({"input_ids": torch.tensor([[0, 1, 2]]), "response_mask": torch.ones(1, 2)}, batch_size=[1])
    with pytest.raises(ValueError, match=message):
        engine.compute(batch, loss_fn, forward_only=False, **kwargs)


@pytest.mark.parametrize(
    ("stage", "embedding", "mtp", "shape_only"),
    [
        (0, "rope", False, False),
        (1, "rope", False, True),
        (1, "yarn", False, True),
        (1, "mrope", False, False),
        (1, "rope", True, False),
        (2, "rope", False, False),
    ],
)
def test_only_supported_middle_stages_consume_shapes(engine, monkeypatch, stage, embedding, mtp, shape_only):
    state = engine.state
    state.config = replace(state.config, pp=3)
    ps = sys.modules["megatron.core"].parallel_state
    ps.is_pipeline_first_stage = lambda: stage == 0
    ps.is_pipeline_last_stage = lambda: stage == 2
    monkeypatch.setitem(sys.modules, "megatron.core.models.gpt", SimpleNamespace(GPTModel=_Bigram))
    sys.modules["megatron.core.utils"].unwrap_model = lambda model: model
    model = state.model[0]
    model.pre_process = stage == 0
    model.post_process = stage == 2
    model.position_embedding_type = embedding
    model.mtp_process = mtp
    pipeline = MegatronEngine(state)
    assert pipeline.shape_only is shape_only
    assert not pipeline.trim_padding
    if not shape_only:
        return

    def schedule(forward_step_func, data_iterator, model, num_microbatches, seq_length, micro_batch_size, **kwargs):
        assert (seq_length, micro_batch_size, num_microbatches) == (32, 2, 2)
        for _ in range(num_microbatches):
            activation, loss = forward_step_func(data_iterator, model[0])
            assert activation is model[0].table and loss is None

    def forward(tokens, positions, **kwargs):
        assert tokens is positions is None
        return model.table

    model.forward = forward
    pipeline.schedule = schedule
    batch = TensorDict({"input_ids": torch.empty(2, 32, device="meta", dtype=torch.long)}, batch_size=[2])
    batches = iter([batch, batch, batch])
    assert pipeline.run(batches, 2, "ppo", forward_only=False) == (None, {})
    assert list(batches) == [batch]
