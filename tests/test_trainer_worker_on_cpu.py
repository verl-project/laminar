# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Run two real Gloo training processes behind the HTTP service, with a tiny torch policy."""

import json
import os
import sys
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from laminar.data import NeoTensorDict, initialize_storage
from laminar.data._storage import runtime
from laminar.trainer import TrainerClient, TrainerError
from laminar.trainer.backends.megatron.engine import _cp_logprobs
from laminar.trainer.losses import compute_loss
from laminar.trainer.worker import RequestDataset, WorkerSession, _finish, run_worker
from test_trainer_http_on_cpu import serve_trainer


def test_poll_retries_only_before_dispatch(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr("laminar.trainer.worker.time.sleep", sleep)
    calls = []

    def poll(request):
        calls.append(request)
        assert request.url.path == "/internal/next"
        assert request.extensions["timeout"]["read"] > 60
        if len(calls) == 1:
            raise httpx.ConnectError("worker started first")
        if len(calls) == 2:
            return httpx.Response(200, json={"request_id": "ready"})
        raise httpx.ReadTimeout("response lost")

    with httpx.Client(base_url="http://trainer", transport=httpx.MockTransport(poll)) as http:
        dataset = RequestDataset(None, http)
        assert dataset._poll() == {"request_id": "ready"}
        with pytest.raises(httpx.ReadTimeout):
            dataset._poll()
        assert len(calls) == 3
        sleep.assert_called_once()
        http.post = Mock(side_effect=httpx.ConnectTimeout("offline"))
        with pytest.raises(httpx.ConnectTimeout):
            dataset._poll()
        assert http.post.call_count == 4


@pytest.mark.parametrize("failure", [409, 422, httpx.ConnectError("offline"), httpx.ReadError("lost response")])
def test_failed_result_cleans_up_only_definitely_undelivered_outputs(tensor_storage, tmp_path, failure):
    scores = TensorDict({"logprobs": torch.ones(1, 2)}, [1])
    result = NeoTensorDict.from_tensordict(scores)
    replies = [{"dp_rank": 0, "sums": {"tokens": 2, "loss": 1.0}, "loss_fn_outputs": result.to_meta()}]
    session = WorkerSession(Mock(dp_size=1), 1)

    def fail(request):
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure)

    with httpx.Client(base_url="http://trainer", transport=httpx.MockTransport(fail)) as http:
        with pytest.raises(httpx.HTTPError):
            _finish(http, session, {"op": "forward", "request_id": "r"}, replies)
    if isinstance(failure, httpx.ReadError):
        torch.testing.assert_close(result.to_local()["logprobs"], scores["logprobs"])
        result.delete_data()
    assert not list((tmp_path / "test-job").iterdir())


def test_train_step_rejects_invalid_lr_before_reset_or_schedule():
    session = WorkerSession(Mock(), 1)
    with pytest.raises(ValueError, match="lr"):
        session.execute({"op": "train_step", "optim_params": {"lr": -1}}, None)
    session.engine.zero_grad.assert_not_called()
    session.engine.run.assert_not_called()


def _check_distributed_preflight(rank, group):
    # Simulate one intermediate stage and the loss stage. Only the latter
    # reads the invalid mask in the tail. Neither may enter the schedule.
    engine = Mock(dp_size=1, dp_rank=0, pipeline_parallel_size=3, expert_parallel_size=1, shape_only=rank == 0)
    session = WorkerSession(engine, 2)
    mask = torch.ones(3, 2)
    mask[2, 1] = torch.nan
    data = TensorDict({"input_ids": torch.ones(3, 5, dtype=torch.long), "response_mask": mask}, [3])
    batch = NeoTensorDict.from_tensordict(data)
    request = {
        "op": "train_step",
        "optim_params": None,
        "loss_fn": "cross_entropy",
        "kwargs": {},
        "batch": batch.to_meta(),
    }
    with pytest.raises(RuntimeError, match="Rank 1: ValueError: response_mask"):
        session.execute(request, group)
    engine.run.assert_not_called()
    engine.zero_grad.assert_not_called()
    batch.delete_data()
    mask[2, 1] = 1
    batch = NeoTensorDict.from_tensordict(data)
    parts = list(session._batches(batch, "cross_entropy", group))
    assert [tuple(part["input_ids"].shape) for part in parts] == [(2, 5), (1, 5)]
    if rank == 0:
        assert all(part["input_ids"].is_meta and "response_mask" not in part for part in parts)
    else:
        assert all(not part["input_ids"].is_meta and "response_mask" in part for part in parts)
    batch.delete_data()

    # EP ranks own different rows. A malformed tail on one DP shard must
    # prevent its peer from entering the first expert all-to-all.
    engine = Mock(dp_size=2, dp_rank=rank, pipeline_parallel_size=1, expert_parallel_size=2, shape_only=False)
    session = WorkerSession(engine, 2)
    data = torch.cat([data, data])
    data["response_mask"][5, 1] = 2
    batch = NeoTensorDict.from_tensordict(data)
    request["batch"] = batch.to_meta()
    with pytest.raises(RuntimeError, match="Rank 1: ValueError: response_mask"):
        session.execute(request, group)
    engine.run.assert_not_called()
    engine.zero_grad.assert_not_called()
    batch.delete_data()


def _check_missing_block_before_schedule(rank, group):
    message = [None]
    if rank == 0:
        batch = NeoTensorDict.from_tensordict(TensorDict({"input_ids": torch.arange(16).reshape(4, 4)}, [4]))
        message[0] = batch.to_meta()
        last = batch["input_ids"].spans[-1]
        runtime().store(last.store_id).delete_many([last.key])
    dist.broadcast_object_list(message, src=0, group=group)
    engine = Mock(dp_size=2, dp_rank=rank, pipeline_parallel_size=1, expert_parallel_size=1, shape_only=False)
    session = WorkerSession(engine, 1)
    request = {"op": "train_step", "optim_params": None, "loss_fn": "cross_entropy", "kwargs": {}, "batch": message[0]}
    with pytest.raises(RuntimeError, match="Rank 1: FileNotFoundError"):
        session.execute(request, group)
    engine.run.assert_not_called()
    engine.zero_grad.assert_not_called()
    if rank == 0:
        batch.delete_data()


class _CPUTrainingEngine:
    """Use deterministic scalar logits to check the trainer's grouping of updates."""

    def __init__(self, path):
        self.dp_size = dist.get_world_size()
        self.dp_rank = self.dp_size - dist.get_rank() - 1  # Force merge to restore sample order.
        self.root = path
        self.theta = torch.tensor(0.5, requires_grad=True)
        self.zero_grad()

    def zero_grad(self):
        self.theta.grad = None
        self.tokens = torch.zeros(())

    def run(self, batches, count, loss_fn, *, forward_only, return_logprobs=True, **kwargs):
        results, sums = [], Counter()
        with torch.set_grad_enabled(not forward_only):
            for _ in range(count):
                batch = next(batches)
                if not torch.isfinite(batch["x"]).all():
                    raise ValueError("Invalid local input")
                lp = torch.nn.functional.logsigmoid(self.theta * batch["x"])
                loss, n, metrics = compute_loss(lp, batch, loss_fn, **kwargs)
                if not forward_only:
                    loss.backward()
                    self.tokens += n
                if return_logprobs:
                    results.append(lp.detach())
                sums.update({k: v.item() for k, v in metrics.items()})
                sums["tokens"] += n.item()
        return (torch.cat(results) if return_logprobs else None), dict(sums)

    def step(self, optim_params):
        lr = (optim_params or {}).get("lr", 0.1)
        dist.all_reduce(self.tokens)
        dist.all_reduce(self.theta.grad)
        with torch.no_grad():
            self.theta.sub_(lr * self.theta.grad / self.tokens)
        self.zero_grad()
        return {"lr": lr, "skipped_iter": 0.0}

    def save_checkpoint(self, global_step):
        file = self.root / f"step-{global_step}-{dist.get_rank()}.pt"
        torch.save(self.theta.detach(), file)
        return str(file)


def _worker(rank, url, root, config):
    initialize_storage({**config, "write_store": ("a", "b")[rank]})
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=(root / "init").as_uri(), world_size=2, rank=rank, timeout=timedelta(seconds=15)
    )
    try:
        group = dist.new_group(backend="gloo", timeout=timedelta(seconds=15))
        _check_distributed_preflight(rank, group)
        _check_missing_block_before_schedule(rank, group)
        # Check the same mirrored sequence layout used by Megatron CP.
        full = torch.arange(16, dtype=torch.float32).view(2, 8)
        indices = ([0, 1, 6, 7], [2, 3, 4, 5])[rank]
        local = full[:, indices].requires_grad_()
        joined = _cp_logprobs(local, group)
        torch.testing.assert_close(joined, full)
        joined.square().sum().backward()
        torch.testing.assert_close(local.grad, 2 * local)
        session = WorkerSession(_CPUTrainingEngine(root), micro_batch_size=2)
        with pytest.raises(ValueError, match="No accumulated gradients"):
            session.execute({"op": "optim_step", "optim_params": None}, group)
        (root / f"ready-{rank}").touch()
        with pytest.raises(RuntimeError, match="Rank 1: ValueError: Invalid local input"):
            run_worker(url, session, group)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo unavailable")
@pytest.mark.parametrize("backend", ["file", "kvrocks"])
def test_distributed_training_service(tmp_path, monkeypatch, reset_tensor_storage, backend):
    if sys.platform == "darwin":
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0")
    urls = os.getenv("LAMINAR_TEST_KVROCKS_URLS")
    if backend == "kvrocks" and not urls:
        pytest.skip("Set LAMINAR_TEST_KVROCKS_URLS to two independent Kvrocks endpoints")
    stores = (
        {name: {"backend": "kvrocks", "url": url} for name, url in zip(("a", "b"), json.loads(urls), strict=True)}
        if backend == "kvrocks"
        else {name: {"backend": "file", "root": str(tmp_path / name)} for name in ("a", "b")}
    )
    config = {"namespace": f"test-{tmp_path.name}", "stores": stores, "write_store": "a", "chunk_bytes": 48}
    initialize_storage(config)
    x = (torch.arange(36, dtype=torch.float32).reshape(12, 3) - 9) / 9
    # Each rank handles six rows across two requests. Token counts vary by rank and request.
    mask = torch.ones_like(x)
    mask[:5, 1:] = 0
    data = TensorDict({"x": x, "response_mask": mask, "advantages": x - 0.1}, batch_size=[12])
    batch = NeoTensorDict.from_tensordict(data)
    with serve_trainer(poll_seconds=0.05) as url:
        context = mp.spawn(_worker, args=(url, tmp_path, config), nprocs=2, join=False)
        try:
            deadline = time.monotonic() + 45
            while not all((tmp_path / f"ready-{i}").exists() for i in range(2)):
                if time.monotonic() >= deadline or context.join(timeout=0.05):
                    pytest.fail("Workers failed to start")
            time.sleep(0.2)  # Several empty polls before the first command.
            with TrainerClient(url, timeout=15) as client:
                result = client.forward(batch, "cross_entropy").result(timeout=15)
                assert {span.store_id for span in result.loss_fn_outputs["logprobs"].spans} == {"a", "b"}
                expected = torch.nn.functional.logsigmoid(0.5 * x)
                torch.testing.assert_close(result.loss_fn_outputs.to_local()["logprobs"], expected)
                assert result.metrics["tokens"] == mask.sum().item()
                assert result.metrics["loss"] == pytest.approx(-(expected * mask).sum().item() / mask.sum().item())

                batch["old_log_probs"] = result.loss_fn_outputs["logprobs"]
                a = client.forward_backward(batch[:6], "ppo")
                check = client.forward(batch[6:], "cross_entropy")
                b = client.forward_backward(batch[6:], "ppo")
                update = client.optim_step({"lr": 0.2})
                saved = client.save_checkpoint(3)
                torch.testing.assert_close(check.result().loss_fn_outputs.to_local()["logprobs"], expected[6:])
                assert update.result().metrics["lr"] == 0.2
                assert Path(saved.result().path).is_file()

                # Compare to a single full-batch update, normalized over all action tokens.
                theta = torch.tensor(0.5, requires_grad=True)
                ratio = (torch.nn.functional.logsigmoid(theta * x) - expected).exp()
                (-(ratio * mask * data["advantages"]).sum() / mask.sum()).backward()
                wanted = theta.detach() - 0.2 * theta.grad
                for rank in range(2):
                    torch.testing.assert_close(torch.load(tmp_path / f"step-3-{rank}.pt", weights_only=True), wanted)

                # train_step discards any prior accumulation, and lr override is not sticky.
                discard = client.forward_backward(batch[:6], "cross_entropy")
                trained = client.train_step(batch, "gspo").result()
                assert trained.metrics["tokens"] == mask.sum().item() and "loss" in trained.metrics
                assert trained.metrics["lr"] == 0.1 and not trained.skipped_iter
                assert Path(client.save_checkpoint(4).result().path).is_file()
                after = client.forward(batch, "cross_entropy").result()
                data["old_log_probs"] = expected
                wanted.requires_grad_()
                loss, count, _ = compute_loss(torch.nn.functional.logsigmoid(wanted * x), data, "gspo")
                (loss / count).backward()
                expected_after = torch.nn.functional.logsigmoid((wanted.detach() - 0.1 * wanted.grad) * x)
                torch.testing.assert_close(after.loss_fn_outputs.to_local()["logprobs"], expected_after)

                for future in [a, b, check, discard]:
                    future.result().loss_fn_outputs.delete_data()
                torch.testing.assert_close(result.loss_fn_outputs.to_local()["logprobs"], expected)
                batch.delete_data()
                with pytest.raises(FileNotFoundError):
                    result.loss_fn_outputs.to_local()
                after.loss_fn_outputs.delete_data()
                # Only rank 1 sees the invalid first sample. Rank 0 must abort before SGD's reductions.
                x[0, 0] = torch.nan
                broken = NeoTensorDict.from_tensordict(data)
                with pytest.raises(TrainerError, match="Rank 1: ValueError: Invalid local input"):
                    client.train_step(broken, "cross_entropy").result(timeout=10)
                broken.delete_data()
            deadline = time.monotonic() + 15
            while not context.join(timeout=1):
                assert time.monotonic() < deadline
        finally:
            for process in context.processes:
                if process.is_alive():
                    process.terminate()
                process.join(5)
