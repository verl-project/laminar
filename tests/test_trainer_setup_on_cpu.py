# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check the trainer's setup decisions without importing NVIDIA extensions."""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from laminar.trainer.backends.megatron import setup


@pytest.mark.parametrize(
    "options",
    [
        {"tp": 0},
        {"cp": -1},
        {"lr": float("nan")},
        {"weight_decay": -0.1},
        {"clip_grad": -1},
        {"clip_grad": float("inf")},
        {"adam_beta1": -0.1},
        {"adam_beta2": 1.0},
        {"adam_beta1": float("nan")},
        {"adam_eps": 0.0},
        {"adam_eps": float("inf")},
        {"distributed_timeout": 0},
        {"distributed_timeout": float("inf")},
        {"distributed_timeout": float("nan")},
        {"recompute_granularity": "unknown"},
        {"recompute_method": "uniform", "recompute_num_layers": 2},
        {"recompute_granularity": "selective", "recompute_num_layers": 2},
        {"recompute_granularity": "full", "recompute_method": "block"},
        {"recompute_granularity": "full", "recompute_method": "uniform", "recompute_num_layers": 0},
    ],
)
def test_invalid_setup_fails_before_starting_process_groups(options):
    with pytest.raises(ValueError):
        setup.MegatronConfig("model", "checkpoints", **options)


@pytest.mark.parametrize("resume", [None, "snapshots/global_step_7"])
def test_model_setup_uses_hf_weights_only_for_initialization(monkeypatch, resume):
    auto_bridge = Mock()
    bridge = Mock()
    auto_bridge.from_hf_pretrained.return_value = auto_bridge.from_hf_config.return_value = bridge
    provider = bridge.to_megatron_provider.return_value
    provider.num_moe_experts = 16
    router = torch.nn.Module()
    router.frozen_expert_bias = False
    router.register_buffer("expert_bias", torch.tensor([1.0, -1.0]))
    provider.provide_distributed_model.return_value = [torch.nn.Sequential(router)]
    monkeypatch.setitem(sys.modules, "megatron.bridge", SimpleNamespace(AutoBridge=auto_bridge))
    monkeypatch.setitem(
        sys.modules, "megatron.core.distributed", SimpleNamespace(DistributedDataParallelConfig=SimpleNamespace)
    )
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoConfig=Mock()))
    config = setup.MegatronConfig(
        "hf", "snapshots", resume_from=resume, tp=2, pp=2, ep=4, cp=2, recompute_granularity="selective"
    )
    model = setup._load_model(config)
    assert model is provider.provide_distributed_model.return_value
    if resume:
        auto_bridge.from_hf_pretrained.assert_not_called()
        auto_bridge.from_hf_config.assert_called_once()
    else:
        auto_bridge.from_hf_pretrained.assert_called_once_with("hf")
    bridge.to_megatron_provider.assert_called_once_with(load_weights=resume is None)
    kwargs = provider.apply_overrides_and_finalize.call_args.kwargs
    assert kwargs["dtype"] == torch.bfloat16
    overrides = kwargs["overrides"]
    assert config.parallel_sizes.items() <= overrides.items()
    assert overrides["expert_tensor_parallel_size"] == 1
    assert overrides["sequence_parallel"] and overrides["calculate_per_token_loss"]
    assert overrides["recompute_granularity"] == "selective" and overrides["recompute_num_layers"] is None
    assert overrides["moe_aux_loss_coeff"] == 0
    assert overrides["moe_z_loss_coeff"] is None
    assert router.frozen_expert_bias
    torch.testing.assert_close(router.expert_bias, torch.tensor([1.0, -1.0]))
    ddp = provider.provide_distributed_model.call_args.kwargs["ddp_config"]
    assert ddp.use_distributed_optimizer and not ddp.overlap_grad_reduce


@pytest.mark.parametrize("updates", [0, 4])
def test_checkpoint_keeps_recipe_progress_separate_from_optimizer_steps(monkeypatch, tmp_path, updates):
    directories = iter([tmp_path / ".staged", tmp_path / "global_step_7"])

    def broadcast(result, src):
        assert src == 0 and result == [None, None]
        result[0] = next(directories)

    checkpoint = Mock()
    checkpoint.ShardedObject.side_effect = lambda key, value, shape, offset: value
    core = SimpleNamespace(dist_checkpointing=checkpoint, parallel_state=Mock())
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.utils", SimpleNamespace(unwrap_model=lambda model: model))
    monkeypatch.setattr(setup.dist, "get_rank", lambda: 2)
    monkeypatch.setattr(setup.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(setup.dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(setup, "_rng_state", lambda: {"rank": 2})
    restore_rng = Mock()
    monkeypatch.setattr(setup, "_restore_rng_state", restore_rng)
    cfg = setup.MegatronConfig("hf", str(tmp_path))
    state = setup.MegatronState(cfg, [Mock()], Mock(), optimizer_steps=updates)
    path = state.save_checkpoint(7)
    assert path == str(tmp_path / "global_step_7")
    checkpoint.ShardedObject.assert_called_once_with("rng", {"rank": 2}, (4,), (2,))
    assert checkpoint.save.call_args.args[1] == str(tmp_path / ".staged")
    saved = checkpoint.save.call_args.args[0]
    assert saved["global_step"] == 7 and saved["optimizer_steps"] == updates
    checkpoint.load_common_state_dict.return_value = checkpoint.load.return_value = saved
    restored = setup.MegatronState(cfg, [Mock()], Mock())
    restored.restore(path)
    assert restored.global_step == 7 and restored.optimizer_steps == updates
    restored.model[0].load_state_dict.assert_called_once_with(saved["model"], strict=True)
    restore_rng.assert_called_once_with({"rank": 2})
    if updates:
        restored.optimizer.load_state_dict.assert_called_once_with(saved["optimizer"])
        assert restored.optimizer.sharded_state_dict.call_args.kwargs["is_loading"]
    else:
        assert "optimizer" not in saved
        restored.optimizer.reload_model_params.assert_called_once()

    wrong_layout = setup.MegatronConfig("hf", str(tmp_path), tp=2)
    with pytest.raises(ValueError, match="original parallel layout"):
        setup.MegatronState(wrong_layout, [Mock()], Mock()).restore(path)


def test_checkpoint_publishes_complete_snapshot_once(monkeypatch, tmp_path):
    checkpoint = Mock()
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(dist_checkpointing=checkpoint))
    monkeypatch.setattr(setup.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(setup.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(setup.dist, "broadcast_object_list", Mock())
    state = setup.MegatronState(setup.MegatronConfig("hf", str(tmp_path)), [Mock()], Mock())
    monkeypatch.setattr(state, "_shards", lambda *, loading: {})
    target = tmp_path / "global_step_7"

    def save(shards, path):
        staging = Path(path)
        assert staging.parent == target.parent and not target.exists()
        (staging / "shard").write_text("weights")
        if checkpoint.save.call_count == 1:
            raise OSError("interrupted")

    checkpoint.save.side_effect = save
    with pytest.raises(OSError, match="interrupted"):
        state.save_checkpoint(7)
    assert state.global_step == 0 and not list(tmp_path.iterdir())
    assert state.save_checkpoint(7) == str(target)
    with pytest.raises(RuntimeError, match="already exists"):
        state.save_checkpoint(7)
    assert checkpoint.save.call_count == 2
    assert list(tmp_path.iterdir()) == [target]
    assert (target / "shard").read_text() == "weights"


@pytest.mark.parametrize("resume", [None, "step_7"])
def test_bootstrap_timeout_and_optimizer_settings_after_restore(monkeypatch, resume):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(setup.random, "seed", Mock())
    monkeypatch.setattr(setup.np.random, "seed", Mock())
    monkeypatch.setattr(torch, "manual_seed", Mock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(setup.dist, "is_initialized", lambda: False)
    monkeypatch.setattr(setup.dist, "init_process_group", Mock())
    monkeypatch.setattr(setup, "_load_model", Mock(return_value=[Mock()]))
    core = SimpleNamespace(parallel_state=Mock(), tensor_parallel=Mock())
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    optimizer = Mock(param_groups=[{"wd_mult": 1.0}, {"wd_mult": 0.0}])
    module = SimpleNamespace(OptimizerConfig=SimpleNamespace, get_megatron_optimizer=Mock(return_value=optimizer))
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer", module)

    def restore(state, path):
        assert path == resume
        state.optimizer.param_groups = [
            {"wd_mult": wd, "weight_decay": 0.5, "betas": (0.9, 0.999), "eps": 1e-8} for wd in (1.0, 0.0)
        ]

    monkeypatch.setattr(setup.MegatronState, "restore", restore)
    config = setup.MegatronConfig(
        "hf",
        "ckpt",
        resume_from=resume,
        distributed_timeout=2700,
        weight_decay=0.02,
        clip_grad=0.0,
        adam_beta1=0.85,
        adam_beta2=0.95,
        adam_eps=1e-6,
    )
    state = setup.build_megatron(config)
    setup.dist.init_process_group.assert_called_once_with(backend="nccl", timeout=timedelta(seconds=2700))
    core.parallel_state.initialize_model_parallel.assert_called_once_with(
        **config.parallel_sizes, distributed_timeout_minutes=45
    )
    optimizer_config = module.get_megatron_optimizer.call_args.args[0]
    assert optimizer_config.clip_grad == 0.0 and optimizer_config.decoupled_weight_decay
    assert (optimizer_config.adam_beta1, optimizer_config.adam_beta2, optimizer_config.adam_eps) == (0.85, 0.95, 1e-6)
    assert [group["weight_decay"] for group in state.optimizer.param_groups] == [0.02, 0.0]
    for group in state.optimizer.param_groups:
        assert group["betas"] == (0.85, 0.95) and group["eps"] == 1e-6
