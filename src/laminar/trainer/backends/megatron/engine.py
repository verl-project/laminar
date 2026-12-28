# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Megatron-Core schedules driven by external batches, independent of megatron.training."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from itertools import chain

import torch
import torch.distributed as dist
from tensordict import TensorDict

from ...losses import compute_loss
from ...tokens import prepare_tokens
from ...validation import validate_batch, validate_optim_params, validate_options
from .setup import MegatronState


def _cp_logprobs(local: torch.Tensor, group) -> torch.Tensor:
    """GSPO needs the whole sequence, but each CP rank differentiates its own tokens only."""
    if group.size() == 1:
        return local
    parts = [torch.empty_like(local) for _ in range(group.size())]
    dist.all_gather(parts, local.detach().contiguous(), group=group)
    parts[group.rank()] = local
    left, right = zip(*(part.chunk(2, dim=1) for part in parts), strict=True)
    return torch.cat((*left, *reversed(right)), dim=1)


class MegatronEngine:
    def __init__(self, state: MegatronState):
        from megatron.core import parallel_state as ps
        from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
        from megatron.core.utils import get_model_config

        self.state = state
        self.device = next(state.model[0].parameters()).device
        self.dp_rank = ps.get_data_parallel_rank()
        self.dp_size = ps.get_data_parallel_world_size()
        self.pipeline_parallel_size = state.config.pp
        self.expert_parallel_size = state.config.ep
        self.trim_padding = state.config.pp == state.config.ep == 1
        self.shape_only = False
        if state.config.pp > 2 and not (ps.is_pipeline_first_stage() or ps.is_pipeline_last_stage()):
            from megatron.core.models.gpt import GPTModel
            from megatron.core.utils import unwrap_model

            gpt = unwrap_model(state.model[0])
            # Dense middle stages derive rotary positions from the incoming activation.
            self.shape_only = (
                isinstance(gpt, GPTModel)
                and gpt.position_embedding_type in ("rope", "yarn")
                and not (gpt.pre_process or gpt.post_process or gpt.mtp_process)
            )
        self.cp_group = ps.get_context_parallel_group()
        self.tp_group = ps.get_tensor_model_parallel_group()
        self.output_rank = ps.is_pipeline_last_stage() and self.tp_group.rank() == self.cp_group.rank() == 0
        self.schedule = get_forward_backward_func()
        cfg = get_model_config(state.model[0])
        # Keep a callback installed so pipeline schedules still finish embedding wgrad.
        # DDP overlap is disabled at construction. Each call contributes raw sums.
        cfg.finalize_model_grads_func = self._record_tokens
        cfg.grad_sync_func = None
        self.zero_grad()

    def zero_grad(self):
        for chunk in self.state.model:
            chunk.zero_grad_buffer()
        self.state.optimizer.zero_grad()
        self._tokens = torch.zeros((), dtype=torch.long, device=self.device)

    def _record_tokens(self, model, num_tokens, **kwargs):
        self._tokens.add_(num_tokens)

    def compute(self, batch: TensorDict, loss_fn: str, *, forward_only: bool, **kwargs):
        """Single micro-batch convenience entry point."""
        return self.run(iter([batch]), 1, loss_fn, forward_only=forward_only, **kwargs)

    def run(
        self,
        batches: Iterator[TensorDict],
        count: int,
        loss_fn: str,
        *,
        forward_only: bool,
        return_logprobs: bool = True,
        temperature: float = 1.0,
        **kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, float]]:
        from megatron.core.tensor_parallel import vocab_parallel_cross_entropy

        validate_options(loss_fn, {"temperature": temperature, **kwargs})
        cp = self.cp_group
        cp_size = cp.size()
        multiple = self.tp_group.size() * (2 * cp_size if cp_size > 1 else 1)
        # The worker preflights the entire PP shard before scheduling. Keep the normal path lazy.
        checked = ((batch, None if self.shape_only else validate_batch(batch, loss_fn)) for batch in batches)
        first, layout = next(checked)
        length = first["input_ids"].size(1)
        seq_length = (length + multiple - 1) // multiple * multiple
        outputs = []
        totals = Counter()

        def forward_step(iterator, model, *unused):
            batch, layout = next(iterator)
            if self.shape_only:
                return model(None, None, attention_mask=None, runtime_gather_output=False), None
            tokens, positions, labels, indices, valid = prepare_tokens(
                batch, multiple, layout=layout, trim_padding=self.trim_padding
            )
            if cp_size > 1:
                from megatron.core.utils import get_batch_on_this_cp_rank

                # Only model inputs use Megatron's zigzag layout. Response indices
                # and loss fields still refer to the reconstructed full sequence.
                shard = get_batch_on_this_cp_rank(
                    {"tokens": tokens, "position_ids": positions, "labels": labels},
                    is_hybrid_cp=False,
                    cp_group=cp,
                )
                tokens, positions, labels = shard["tokens"], shard["position_ids"], shard["labels"]
            tokens, positions, labels = (
                tensor.to(self.device, non_blocking=True) for tensor in (tokens, positions, labels)
            )
            logits = model(tokens, positions, attention_mask=None, runtime_gather_output=False)

            def loss_step(shard):
                # Only the last PP stage evaluates the loss. Never gather the vocabulary.
                if temperature != 1.0:
                    shard = shard.float() / temperature
                local = -vocab_parallel_cross_entropy(shard.contiguous(), labels, tp_group=self.tp_group)
                full = _cp_logprobs(local, cp)
                logprobs = full.gather(1, indices.to(self.device)).masked_fill(~valid.to(self.device), 0)
                fields = batch.select(
                    "response_mask", "old_log_probs", "advantages", "rollout_is_weights", "weights", strict=False
                )
                # The host already checked the mask's values. Avoid a device sync in compute_loss.
                fields["response_mask"] = fields["response_mask"].bool()
                loss, n, metrics = compute_loss(logprobs, fields.to(self.device), loss_fn, **kwargs)
                if self.output_rank:
                    if return_logprobs:
                        outputs.append(logprobs.detach())
                    totals.update(metrics)
                    totals.update(tokens=n)
                # finalize_model_grads sums the denominator across DP and CP.
                return loss, n if cp.rank() == 0 else n.new_zeros(()), {}

            return logits, loss_step

        for chunk in self.state.model:
            chunk.train(not forward_only)
        with torch.set_grad_enabled(not forward_only):
            self.schedule(
                forward_step_func=forward_step,
                data_iterator=chain([(first, layout)], checked),
                model=self.state.model,
                num_microbatches=count,
                seq_length=seq_length,
                micro_batch_size=len(first),
                forward_only=forward_only,
            )
        if not self.output_rank:
            return None, {}
        logprobs = torch.cat(outputs).float().cpu() if return_logprobs else None
        return logprobs, {name: float(value) for name, value in totals.items()}

    def step(self, optim_params: dict[str, float] | None = None) -> dict[str, float]:
        from megatron.core.distributed import finalize_model_grads

        validate_optim_params(optim_params)
        lr = (optim_params or {}).get("lr", self.state.config.lr)
        optimizer = self.state.optimizer
        for group in optimizer.param_groups:
            group["lr"] = lr * group.get("lr_mult", 1.0)
        # Broadcast the last PP stage's count and reduce across the DP+CP group once.
        finalize_model_grads(self.state.model, self._tokens)
        if not self._tokens.item():
            raise ValueError("No valid tokens for optimizer step")
        success, norm, _ = optimizer.step()
        self.state.optimizer_steps += int(success)
        self.zero_grad()
        return {"lr": lr, "grad_norm": float(norm or 0), "skipped_iter": float(not success)}

    def save_checkpoint(self, global_step: int) -> str:
        return self.state.save_checkpoint(global_step)
