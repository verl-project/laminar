# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exercise worker backend selection without a process group or accelerator."""

import sys
from datetime import timedelta
from unittest.mock import Mock

import pytest

from laminar.trainer import backends, worker


@pytest.fixture
def launch(tmp_path, monkeypatch):
    runner = Mock()
    monkeypatch.setattr(worker, "run_worker", runner)
    monkeypatch.setattr(worker.dist, "new_group", Mock())
    monkeypatch.setattr(worker.dist, "is_initialized", lambda: False)

    def start(*args):
        worker.main(["--url", "http://localhost:8080", "--storage-dir", str(tmp_path), *args])
        return runner.call_args.args[1]

    return start


@pytest.mark.parametrize("selector", [[], ["--backend", "megatron"]])
def test_megatron_startup_with_and_without_selector(launch, monkeypatch, selector):
    from laminar.trainer.backends.megatron import engine, setup

    build = Mock()
    monkeypatch.setattr(setup, "build_megatron", build)
    monkeypatch.setattr(engine, "MegatronEngine", Mock())
    session = launch("--model-path", "hf", "--checkpoint-dir", "ckpt", *selector, "--tp", "2", "--lr", "1e-5")
    build.assert_called_once_with(setup.MegatronConfig("hf", "ckpt", tp=2, lr=1e-5))
    assert session.engine is engine.MegatronEngine.return_value


def test_megatron_optimizer_flags(launch, monkeypatch):
    from laminar.trainer.backends.megatron import engine, setup

    build = Mock()
    monkeypatch.setattr(setup, "build_megatron", build)
    monkeypatch.setattr(engine, "MegatronEngine", Mock())
    args = ["--model-path", "hf", "--checkpoint-dir", "ckpt"]
    launch(*args)
    config = build.call_args.args[0]
    assert (config.clip_grad, config.adam_beta1, config.adam_beta2, config.adam_eps) == (1.0, 0.9, 0.999, 1e-8)
    launch(*args, "--clip-grad", "0.5", "--adam-beta1", "0.8", "--adam-beta2", "0.95", "--adam-eps", "1e-6")
    config = build.call_args.args[0]
    assert (config.clip_grad, config.adam_beta1, config.adam_beta2, config.adam_eps) == (0.5, 0.8, 0.95, 1e-6)


def test_megatron_distributed_timeout_and_full_recomputation(launch, monkeypatch):
    from laminar.trainer.backends.megatron import engine, setup

    build = Mock()
    monkeypatch.setattr(setup, "build_megatron", build)
    monkeypatch.setattr(engine, "MegatronEngine", Mock())
    launch(
        "--model-path",
        "hf",
        "--checkpoint-dir",
        "ckpt",
        "--distributed-timeout",
        "3600",
        "--recompute-granularity",
        "full",
        "--recompute-method",
        "uniform",
        "--recompute-num-layers",
        "2",
    )
    config = build.call_args.args[0]
    assert config.distributed_timeout == 3600
    assert (config.recompute_granularity, config.recompute_method, config.recompute_num_layers) == (
        "full",
        "uniform",
        2,
    )
    worker.dist.new_group.assert_called_once_with(backend="gloo", timeout=timedelta(seconds=3600))


def test_new_backend_only_needs_a_package(launch, tmp_path, monkeypatch, capsys):
    for name in ("example", "unused"):
        (tmp_path / name).mkdir()
    (tmp_path / "unused" / "__init__.py").write_text("raise AssertionError('unselected backend imported')")
    (tmp_path / "example" / "__init__.py").write_text(
        "def add_arguments(parser):\n"
        "    parser.add_argument('--size', type=int, required=True)\n"
        "def build_engine(*, size):\n"
        "    return size\n"
    )
    monkeypatch.setattr(backends, "__path__", [str(tmp_path), *backends.__path__])
    try:
        session = launch("--size", "42", "--backend", "example", "--micro-batch-size", "3")
        assert session.engine == 42
        assert session.micro_batch_size == 3
        with pytest.raises(SystemExit, match="2"):
            launch("--backend", "example", "--size", "42", "--tp", "2")
        assert "unrecognized arguments: --tp" in capsys.readouterr().err
    finally:
        sys.modules.pop("laminar.trainer.backends.example", None)
        vars(backends).pop("example", None)
