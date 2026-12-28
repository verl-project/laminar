# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""torchrun entry point and request loop shared by Trainer workers."""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from importlib import import_module
from pkgutil import iter_modules
from typing import Protocol

import httpx
import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.utils.data import IterableDataset

from laminar.data import FileStorage, NeoTensorDict

from . import backends
from .client import http_client
from .validation import validate_batch, validate_optim_params, validate_options


class Engine(Protocol):
    dp_rank: int
    dp_size: int

    def run(
        self,
        batches: Iterator[TensorDict],
        count: int,
        loss_fn: str,
        *,
        forward_only: bool,
        return_logprobs: bool = True,
        **kwargs,
    ) -> tuple[torch.Tensor | None, dict[str, float]]: ...

    def zero_grad(self) -> None: ...
    def step(self, optim_params: dict[str, float] | None) -> dict[str, float]: ...
    def save_checkpoint(self, global_step: int) -> str: ...


class RequestDataset:
    """Yield one command per iteration on every rank. Only rank 0 polls the server."""

    def __init__(self, group, http: httpx.Client | None):
        self.group = group
        self.http = http
        self.failure = None

    def _poll(self):
        # A read failure can mean the server has already handed out a command.
        # Retry only when the connection itself could not be established.
        for delay in (0.25, 0.5, 1.0, None):
            try:
                return (
                    self.http.post("/internal/next", timeout=httpx.Timeout(60, connect=5, read=90))
                    .raise_for_status()
                    .json()
                )
            except (httpx.ConnectError, httpx.ConnectTimeout):
                if delay is None:
                    raise
                time.sleep(delay)

    def __iter__(self) -> Iterator[dict]:
        while True:
            message = [None]
            if self.http is not None:
                try:
                    if not self.failure:
                        message[0] = self._poll()
                except Exception as error:
                    self.failure = str(error)
                if self.failure:
                    message[0] = {"abort": self.failure}
            dist.broadcast_object_list(message, src=0, group=self.group)
            if message[0] is None:
                continue  # Idle tick, not a command.
            if "abort" in message[0]:
                raise RuntimeError(message[0]["abort"])
            yield message[0]


class QueueDataset(IterableDataset):
    """Materialize only this DP shard, one micro-batch at a time."""

    def __init__(self, batch: NeoTensorDict, micro_batch_size: int):
        self.batch = batch
        self.size = micro_batch_size

    def __iter__(self):
        for start in range(0, len(self.batch), self.size):
            yield self.batch[start : start + self.size].to_local()


@contextmanager
def _check_computation(group):
    """Propagate a local input or computation error before any rank starts an update."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    # Use the host group even if a CUDA operation failed. An error inside an
    # unfinished model collective still relies on the process group timeout.
    size = dist.get_world_size(group)
    failed = torch.tensor(dist.get_rank() if error is not None else size)
    dist.all_reduce(failed, op=dist.ReduceOp.MIN, group=group)
    if failed.item() < size:
        message = [f"{type(error).__name__}: {error}"]
        dist.broadcast_object_list(message, src=failed.item(), group=group)
        raise RuntimeError(f"Rank {failed.item()}: {message[0]}") from error


class WorkerSession:
    def __init__(self, engine: Engine, storage: FileStorage, micro_batch_size: int):
        if micro_batch_size < 1:
            raise ValueError("micro_batch_size must be positive")
        self.engine = engine
        self.storage = storage
        self.micro_batch_size = micro_batch_size
        self._has_pending_gradients = False

    def _update(self, params):
        if not self._has_pending_gradients:
            raise ValueError("No accumulated gradients")
        metrics = self.engine.step(params)
        self._has_pending_gradients = False
        return metrics

    def _batches(self, local: NeoTensorDict, loss_fn: str, group) -> Iterator[TensorDict]:
        dataset = QueueDataset(local, self.micro_batch_size)
        pp = getattr(self.engine, "pipeline_parallel_size", 1)
        ep = getattr(self.engine, "expert_parallel_size", 1)
        if pp == ep == 1:
            return iter(dataset)

        # Check even the tail before a peer can block in pipeline P2P
        # or an expert all-to-all. Keep the mmap views until execution.
        with _check_computation(group):
            if getattr(self.engine, "shape_only", False):
                # Intermediate stages only need the width from one mmap header.
                row = self.storage.get(local["input_ids"].slice(0, 1))
                ids = row.new_empty((len(local), row.size(1)), device="meta")
                shapes = TensorDict({"input_ids": ids}, [len(local)])
                return iter(shapes.split(self.micro_batch_size))

            checked = []
            shape = None
            for part in dataset:
                validate_batch(part, loss_fn)
                current = (part["input_ids"].size(1), part["response_mask"].size(1))
                if shape is not None and shape != current:
                    raise ValueError("Inconsistent sequence or response width within a shard")
                shape = current
                checked.append(part)
            return iter(checked)

    def execute(self, request: dict, group) -> dict:
        op = request["op"]
        if op == "save_checkpoint":
            if self._has_pending_gradients:
                raise ValueError("Save checkpoints at optimizer boundaries, after optim_step")
            step = request["global_step"]
            if step is None:
                raise ValueError("Missing global_step")
            return {"path": self.engine.save_checkpoint(step), "type": "save_weights"}
        if op in ("train_step", "optim_step"):
            validate_optim_params(request["optim_params"])
        if op == "optim_step":
            return {"metrics": self._update(request["optim_params"])}
        if op not in ("forward", "forward_backward", "train_step"):
            raise ValueError(f"Unsupported operation: {op}")

        validate_options(request["loss_fn"], request["kwargs"])
        batch = NeoTensorDict.from_meta(request["batch"], self.storage)
        size, remainder = divmod(len(batch), self.engine.dp_size)
        if remainder or not size:
            raise ValueError(f"Batch size {len(batch)} must be positive and divisible by DP size {self.engine.dp_size}")
        start = self.engine.dp_rank * size
        batches = self._batches(batch[start : start + size], request["loss_fn"], group)
        if op == "train_step":
            self.engine.zero_grad()
            self._has_pending_gradients = False

        # The pipeline scheduler expects a fixed shape per schedule call. A smaller
        # last micro-batch gets a separate call, still within this optimizer update.
        full, tail = divmod(size, self.micro_batch_size)
        outputs = []
        totals = Counter()
        with _check_computation(group):
            for count in (full, int(bool(tail))):
                if not count:
                    continue
                logprobs, sums = self.engine.run(
                    batches,
                    count,
                    request["loss_fn"],
                    forward_only=op == "forward",
                    return_logprobs=op != "train_step",
                    **request["kwargs"],
                )
                if logprobs is not None:
                    outputs.append(logprobs)
                totals.update(sums)
            if any(not math.isfinite(value) for value in totals.values()):
                raise ValueError("Non-finite loss or metrics")

        reply = {}
        if op != "forward":
            self._has_pending_gradients = True
        if op == "train_step":
            update = self._update(request["optim_params"])
            reply = {"skipped_iter": bool(update["skipped_iter"]), "metrics": update}
        elif outputs:
            result = TensorDict({"logprobs": torch.cat(outputs)}, batch_size=[size])
            reply = {
                "loss_fn_output_type": request["loss_fn"],
                "loss_fn_outputs": NeoTensorDict.from_tensordict(result, self.storage).to_meta(),
            }
        if totals:
            reply.update(dp_rank=self.engine.dp_rank, sums=dict(totals))
        return reply

    def merge(self, op: str, replies: list[dict]) -> dict:
        """On rank zero, restore global row order without reading any tensor payload."""
        if op not in ("forward", "forward_backward", "train_step"):
            return replies[0]
        shards = sorted((r for r in replies if "dp_rank" in r), key=lambda r: r["dp_rank"])
        if [r["dp_rank"] for r in shards] != list(range(self.engine.dp_size)):
            raise RuntimeError("Expected one result per DP shard")
        sums = Counter()
        for shard in shards:
            sums.update(shard["sums"])
        count = sums.pop("tokens")
        result = {k: v for k, v in shards[0].items() if k not in ("sums", "dp_rank")}
        metrics = result.setdefault("metrics", {})
        metrics.update({name: value / max(count, 1) for name, value in sums.items()})
        metrics["tokens"] = count
        if op != "train_step":
            parts = [NeoTensorDict.from_meta(r["loss_fn_outputs"], self.storage) for r in shards]
            result["loss_fn_outputs"] = NeoTensorDict.cat(parts).to_meta()
        return result


def _release_outputs(replies, storage):
    for reply in replies:
        if "loss_fn_outputs" in reply:
            try:
                NeoTensorDict.from_meta(reply["loss_fn_outputs"], storage).release()
            except OSError:
                logging.exception("Failed to remove partial trainer output")


def _finish(http, session, request, replies):
    error = next((r["error"] for r in replies if "error" in r), None)
    result = {"request_id": request["request_id"]}
    if error is None:
        try:
            output = session.merge(request["op"], replies)
            if any(not math.isfinite(v) for v in (output.get("metrics") or {}).values()):
                raise ValueError("Non-finite trainer metrics")
            result["output"] = output
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if error:
        _release_outputs(replies, session.storage)
        result["error"] = error
    try:
        http.post("/internal/result", json=result).raise_for_status()
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.HTTPStatusError) as exc:
        # Only a connection failure or explicit rejection proves the client
        # cannot have received these references. A lost response is ambiguous.
        if not error and (not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code in (401, 409, 422)):
            _release_outputs(replies, session.storage)
        raise
    return error


def run_worker(url: str, session: WorkerSession, group):
    leader = dist.get_rank() == 0
    http = http_client(url, timeout=60) if leader else None
    requests = RequestDataset(group, http)
    try:
        for request in requests:
            try:
                reply = session.execute(request, group)
            except Exception as error:
                logging.exception("Trainer request %s failed", request["request_id"])
                reply = {"error": f"{type(error).__name__}: {error}"}
            replies = [None] * dist.get_world_size(group) if leader else None
            dist.gather_object(reply, replies, dst=0, group=group)
            if leader:
                try:
                    requests.failure = _finish(http, session, request, replies)
                except Exception as exc:
                    requests.failure = f"Failed to deliver worker result: {exc}"
    finally:
        if http:
            http.close()


def main(argv: list[str] | None = None):
    # Only import the selected backend, even when listing available choices in --help.
    names = sorted(m.name for m in iter_modules(backends.__path__) if m.ispkg and not m.name.startswith("_"))
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--backend", choices=names, default="megatron", help="Trainer backend (default: %(default)s)")
    selected, _ = selector.parse_known_args(argv)
    backend = import_module(f".{selected.backend}", backends.__name__)

    parser = argparse.ArgumentParser(description=__doc__, parents=[selector], allow_abbrev=False)
    parser.add_argument("--url", required=True)
    parser.add_argument("--storage-dir", required=True)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    backend.add_arguments(parser)
    args = vars(parser.parse_args(argv))
    args.pop("backend")
    url = args.pop("url")
    storage = FileStorage(args.pop("storage_dir"))
    micro_batch_size = args.pop("micro_batch_size")
    try:
        engine = backend.build_engine(**args)
        control_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=args.get("distributed_timeout", 1800)))
        run_worker(url, WorkerSession(engine, storage, micro_batch_size), control_group)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
