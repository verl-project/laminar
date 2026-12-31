# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Run on one or two local GPUs. Two ranks also exercise TP, PP, CP and MoE EP."""

import os
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from tensordict import TensorDict

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or "LOCAL_RANK" not in os.environ
    or os.getenv("WORLD_SIZE") not in ("1", "2")
    or os.getenv("WORLD_SIZE") != os.getenv("LOCAL_WORLD_SIZE"),
    reason="torchrun --standalone --nproc-per-node=2 -m pytest tests/test_trainer_megatron_on_gpu.py",
)


@pytest.fixture(scope="module")
def nccl_group():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        yield dist.get_rank()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("layout", ["dp", "tp", "pp", "cp", "ep"] if os.getenv("WORLD_SIZE") == "2" else ["dp"])
def test_hf_logprobs_and_training(tmp_path, nccl_group, layout):
    from megatron.core import parallel_state
    from transformers import LlamaConfig, LlamaForCausalLM

    from laminar.trainer.backends.megatron.engine import MegatronEngine
    from laminar.trainer.backends.megatron.setup import MegatronConfig, build_megatron

    rank = nccl_group
    torch.manual_seed(12)
    architecture = dict(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    if layout == "ep":
        from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

        # Route each token to both experts so BF16 rounding cannot change the selected set.
        hf = Qwen3MoeForCausalLM(
            Qwen3MoeConfig(**architecture, num_experts=2, num_experts_per_tok=2, moe_intermediate_size=256)
        )
    else:
        hf = LlamaForCausalLM(LlamaConfig(**architecture))
    hf = hf.to(device="cuda", dtype=torch.bfloat16).eval()
    if rank == 0:
        hf.save_pretrained(tmp_path / "hf")
    # pytest allocates a different temporary directory in each process.
    shared = [tmp_path]
    dist.broadcast_object_list(shared, src=0)
    tmp_path = shared[0]
    tokens = torch.randint(1, 512, (2, 64), generator=torch.Generator().manual_seed(123))
    # TP, PP and CP share one DP shard. EP distributes experts over distinct DP ranks.
    shared_shard = layout in ("tp", "pp", "cp")
    dp_rank = 0 if shared_shard else rank
    if dp_rank:
        tokens[1] = tokens[1].flip(0)
    mask = torch.ones(2, 32, dtype=torch.bool)
    mask[0, 8 + dp_rank :] = False
    batch = TensorDict({"input_ids": tokens, "response_mask": mask}, batch_size=[2])
    with torch.no_grad():
        logits = hf(tokens.cuda()).logits[:, -33:-1].float()
        expected = logits.log_softmax(-1).gather(-1, tokens[:, -32:].cuda().unsqueeze(-1)).squeeze(-1).cpu()

    sizes = {} if layout == "dp" else {layout: 2}
    config = MegatronConfig(str(tmp_path / "hf"), str(tmp_path / "checkpoints"), lr=1e-4, **sizes)

    def forward(engine):
        result = engine.compute(batch, "cross_entropy", forward_only=True)[0]
        if not shared_shard:
            return result
        # Only the last PP stage's TP=CP=0 worker should own the output.
        owners = torch.tensor(int(result is not None), device="cuda")
        dist.all_reduce(owners)
        assert owners.item() == 1
        scores = torch.zeros_like(expected, device="cuda")
        if result is not None:
            scores.copy_(result)
        dist.all_reduce(scores)
        return scores.cpu()

    def update(engine, *, split):
        if split:
            for part in batch.split(1):
                engine.compute(part, "cross_entropy", forward_only=False)
        else:
            result, _ = engine.run(iter(batch.split(1)), 2, "cross_entropy", forward_only=False, return_logprobs=False)
            assert result is None
        metrics = engine.step()
        assert not metrics["skipped_iter"] and metrics["grad_norm"] > 0

    try:
        engine = MegatronEngine(build_megatron(config))
        initial = forward(engine)
        torch.testing.assert_close(initial, expected, atol=0.05, rtol=0.005)
        update(engine, split=False)
        updated = forward(engine)
        assert not torch.equal(initial, updated)
        common_row = updated[0].cuda()
        dist.broadcast(common_row, src=0)
        torch.testing.assert_close(updated[0], common_row.cpu())
        if layout != "dp":
            return
        path = engine.save_checkpoint(7)
        # Compare uninterrupted training with a restart that splits the second update
        # across requests with unequal numbers of valid tokens.
        update(engine, split=False)
        uninterrupted = forward(engine)
        del engine
        parallel_state.destroy_model_parallel()
        resumed = MegatronEngine(build_megatron(replace(config, resume_from=path)))
        assert resumed.state.global_step == 7 and resumed.state.optimizer_steps == 1
        update(resumed, split=True)
        torch.testing.assert_close(forward(resumed), uninterrupted, atol=0.05, rtol=0.005)
    finally:
        parallel_state.destroy_model_parallel()
