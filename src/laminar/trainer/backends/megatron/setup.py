# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""torchrun bootstrap and native Megatron-Core checkpoints for the trainer workers."""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from .engine import MegatronEngine


@dataclass(frozen=True)
class MegatronConfig:
    model_path: str
    checkpoint_dir: str
    resume_from: str | None = None
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    lr: float = 1e-6
    seed: int = 1234
    weight_decay: float = 0.01
    clip_grad: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    distributed_timeout: float = 1800
    recompute_granularity: str | None = None
    recompute_method: str | None = None
    recompute_num_layers: int | None = None

    def __post_init__(self):
        if min(self.tp, self.pp, self.cp, self.ep) < 1:
            raise ValueError("Parallel sizes must be positive")
        for name in ("lr", "weight_decay", "clip_grad"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("adam_beta1", "adam_beta2"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        for name in ("adam_eps", "distributed_timeout"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be finite and positive")
        if self.recompute_granularity not in (None, "selective", "full"):
            raise ValueError("recompute_granularity must be selective or full")
        if self.recompute_granularity == "full":
            if self.recompute_method not in ("block", "uniform") or (self.recompute_num_layers or 0) < 1:
                raise ValueError("Full recomputation requires a block or uniform method and a positive layer count")
        elif self.recompute_method is not None or self.recompute_num_layers is not None:
            raise ValueError("recompute_method and recompute_num_layers require full recomputation")

    @property
    def parallel_sizes(self) -> dict[str, int]:
        # Match Bridge's ETP default for MoE models.
        return {
            "tensor_model_parallel_size": self.tp,
            "pipeline_model_parallel_size": self.pp,
            "context_parallel_size": self.cp,
            "expert_model_parallel_size": self.ep,
            "expert_tensor_parallel_size": 1 if self.ep > 1 else self.tp,
        }


def _load_model(config: MegatronConfig):
    from megatron.bridge import AutoBridge
    from megatron.core.distributed import DistributedDataParallelConfig

    if config.resume_from is None:
        bridge = AutoBridge.from_hf_pretrained(config.model_path)
    else:
        from transformers import AutoConfig

        # A resume needs the architecture but must not reload all original HF shards.
        bridge = AutoBridge.from_hf_config(AutoConfig.from_pretrained(config.model_path))

    provider = bridge.to_megatron_provider(load_weights=config.resume_from is None)
    overrides = {
        **config.parallel_sizes,
        "parallel_output": True,
        "sequence_parallel": config.tp > 1,
        "virtual_pipeline_model_parallel_size": None,
        "pipeline_dtype": torch.bfloat16,
        "recompute_granularity": config.recompute_granularity,
        "recompute_method": config.recompute_method,
        "recompute_num_layers": config.recompute_num_layers,
        "calculate_per_token_loss": True,
        "hidden_dropout": 0.0,
        "attention_dropout": 0.0,
        "perform_initialization": False,
        "cuda_graph_impl": "none",
    }
    if provider.num_moe_experts:
        overrides.update(
            moe_token_dispatcher_type="alltoall",
            moe_aux_loss_coeff=0.0,
            moe_z_loss_coeff=None,
            moe_router_load_balancing_type="none",
        )
    provider.apply_overrides_and_finalize(dtype=torch.bfloat16, overrides=overrides)
    # Eager gradient reductions would synchronize *per request* instead of once at optim_step.
    ddp = DistributedDataParallelConfig(
        use_distributed_optimizer=True, grad_reduce_in_fp32=True, overlap_grad_reduce=False, overlap_param_gather=False
    )
    model = provider.provide_distributed_model(ddp_config=ddp, bf16=True)
    if provider.num_moe_experts:
        # Keep the pretrained routing bias, but never update it from padded-token counts.
        for chunk in model:
            for module in chunk.modules():
                if hasattr(module, "frozen_expert_bias") and getattr(module, "expert_bias", None) is not None:
                    module.frozen_expert_bias = True
    return model


def _rng_state() -> dict:
    from megatron.core.tensor_parallel import get_cuda_rng_tracker

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
        "tracker": get_cuda_rng_tracker().get_states(),
    }


def _restore_rng_state(state: dict):
    from megatron.core.tensor_parallel import get_cuda_rng_tracker

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    get_cuda_rng_tracker().set_states(state["tracker"])


def _checkpoint_on_rank_zero(action: Callable[[], Path]) -> Path:
    """Share the directory name or filesystem error before any rank can continue."""
    result = [None, None]
    if dist.get_rank() == 0:
        try:
            result[0] = action()
        except Exception as error:
            result[1] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(result[1])
    return result[0]


@dataclass
class MegatronState:
    config: MegatronConfig
    model: list[torch.nn.Module]
    optimizer: Any
    optimizer_steps: int = 0
    global_step: int = 0

    def _shards(self, *, loading: bool) -> dict:
        from megatron.core import dist_checkpointing, parallel_state
        from megatron.core.utils import unwrap_model

        # Strip DDP and Float16Module so keys match the model used by load_state_dict.
        metadata = {"dp_cp_group": parallel_state.get_data_parallel_group(with_context_parallel=True)}
        shards = {
            "model": unwrap_model(self.model[0]).sharded_state_dict(metadata=metadata),
            "rng": dist_checkpointing.ShardedObject("rng", _rng_state(), (dist.get_world_size(),), (dist.get_rank(),)),
        }
        # Adam moments are lazily allocated on the first successful update.
        if self.optimizer_steps:
            shards["optimizer"] = self.optimizer.sharded_state_dict(
                shards["model"], is_loading=loading, metadata={"distrib_optim_sharding_type": "dp_reshardable"}
            )
        return shards

    def save_checkpoint(self, global_step: int) -> str:
        """Collective, synchronous save to a shared directory at an update boundary."""
        from megatron.core import dist_checkpointing

        path = Path(self.config.checkpoint_dir) / f"global_step_{global_step}"

        def prepare() -> Path:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(f"Checkpoint already exists: {path}")
            return Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))

        staging = _checkpoint_on_rank_zero(prepare)
        try:
            shards = self._shards(loading=False)
            shards.update(
                global_step=global_step,
                optimizer_steps=self.optimizer_steps,
                world_size=dist.get_world_size(),
                parallel_sizes=self.config.parallel_sizes,
            )
            # A synchronous Megatron save ends with a barrier after all shards and metadata.
            dist_checkpointing.save(shards, str(staging))
            _checkpoint_on_rank_zero(lambda: staging.rename(path))
        except Exception:
            if dist.get_rank() == 0:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        self.global_step = global_step
        return str(path)

    def restore(self, path: str):
        from megatron.core import dist_checkpointing
        from megatron.core.utils import unwrap_model

        common = dist_checkpointing.load_common_state_dict(path)
        if common["world_size"] != dist.get_world_size() or common["parallel_sizes"] != self.config.parallel_sizes:
            raise ValueError("Restoring rank-local RNG and optimizer shards requires the original parallel layout")
        self.optimizer_steps = common["optimizer_steps"]
        checkpoint = dist_checkpointing.load(self._shards(loading=True), path)
        unwrap_model(self.model[0]).load_state_dict(checkpoint["model"], strict=True)
        if self.optimizer_steps:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        else:
            self.optimizer.reload_model_params()
        self.global_step = checkpoint["global_step"]
        _restore_rng_state(checkpoint["rng"])


def build_megatron(config: MegatronConfig) -> MegatronState:
    """Initialize one Megatron worker in a torchrun process."""
    if not torch.cuda.is_available():
        raise RuntimeError("Megatron trainer workers require CUDA")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", timeout=timedelta(seconds=config.distributed_timeout))

    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer

    parallel_state.initialize_model_parallel(
        **config.parallel_sizes, distributed_timeout_minutes=config.distributed_timeout / 60
    )
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    tensor_parallel.model_parallel_cuda_manual_seed(config.seed)
    model = _load_model(config)
    optimizer_config = OptimizerConfig(
        lr=config.lr,
        weight_decay=config.weight_decay,
        clip_grad=config.clip_grad,
        adam_beta1=config.adam_beta1,
        adam_beta2=config.adam_beta2,
        adam_eps=config.adam_eps,
        decoupled_weight_decay=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_distributed_optimizer=True,
    )
    optimizer = get_megatron_optimizer(optimizer_config, model)
    state = MegatronState(config=config, model=model, optimizer=optimizer)
    if config.resume_from is not None:
        state.restore(config.resume_from)
    # FusedAdam reads these from the groups that load_state_dict replaces on resume.
    for group in optimizer.param_groups:
        group["weight_decay"] = config.weight_decay * group["wd_mult"]
        group["betas"] = (config.adam_beta1, config.adam_beta2)
        group["eps"] = config.adam_eps
    return state


def add_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("Megatron")
    group.add_argument("--model-path", required=True)
    group.add_argument("--checkpoint-dir", required=True)
    group.add_argument("--resume-from")
    for name in ("tp", "pp", "cp", "ep"):
        group.add_argument(f"--{name}", type=int, default=getattr(MegatronConfig, name))
    for name in ("lr", "weight_decay", "clip_grad", "adam_beta1", "adam_beta2", "adam_eps"):
        group.add_argument(f"--{name.replace('_', '-')}", type=float, default=getattr(MegatronConfig, name))
    group.add_argument("--seed", type=int, default=MegatronConfig.seed)
    group.add_argument(
        "--distributed-timeout", type=float, default=MegatronConfig.distributed_timeout, metavar="SECONDS"
    )
    group.add_argument("--recompute-granularity", choices=["full", "selective"])
    group.add_argument("--recompute-method", choices=["uniform", "block"])
    group.add_argument("--recompute-num-layers", type=int)


def build_engine(**kwargs) -> MegatronEngine:
    # The engine consumes MegatronState from this module.
    from .engine import MegatronEngine

    return MegatronEngine(build_megatron(MegatronConfig(**kwargs)))
