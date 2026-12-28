# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Ordered HTTP submission, independent of the thread(s) consuming the results."""

from __future__ import annotations

import asyncio
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import httpx

from laminar.data import FileStorage, NeoTensorDict

from .api import (
    ForwardBackwardOutput,
    OptimStepResponse,
    SaveWeightsResponse,
    TrainerFuture,
    TrainStepOutput,
)


class TrainerError(RuntimeError):
    """A request failed or was aborted after an earlier failure."""


class _Future[T](Future[T]):
    def __await__(self):
        # _submit marks this future running before returning it. Cancelling one
        # asyncio wrapper cannot cancel the request or any other waiter.
        return asyncio.wrap_future(self).__await__()


@dataclass
class _ForwardResult:
    loss_fn_output_type: str
    loss_fn_outputs: NeoTensorDict
    metrics: dict[str, float]


@dataclass
class _OptimResult:
    metrics: dict[str, float] | None


@dataclass
class _TrainResult:
    metrics: dict[str, float]
    skipped_iter: bool


@dataclass
class _Checkpoint:
    path: str
    type: Literal["save_weights"] | None = "save_weights"


def _decode(op: str, data: dict, storage: FileStorage):
    if op in ("forward", "forward_backward"):
        data["loss_fn_outputs"] = NeoTensorDict.from_meta(data["loss_fn_outputs"], storage)
        return _ForwardResult(**data)
    return {
        "optim_step": _OptimResult,
        "train_step": _TrainResult,
        "save_checkpoint": _Checkpoint,
    }[op](**data)


def http_client(url: str, *, timeout: float) -> httpx.Client:
    token = os.getenv("LAMINAR_TRAINER_TOKEN")
    return httpx.Client(
        base_url=url.rstrip("/"),
        timeout=timeout,
        trust_env=False,
        headers={"Authorization": f"Bearer {token}"} if token else {},
    )


class TrainerClient:
    """One submitting client per session. Use as a context manager to drain pending requests."""

    def __init__(self, url: str, storage: FileStorage, *, timeout: float = 3600):
        self.storage = storage
        self._http = http_client(url, timeout=timeout)
        # Each 15 s heartbeat resets the read timeout while the worker is busy.
        self._result_timeout = httpx.Timeout(timeout, read=60)
        self._submitter = ThreadPoolExecutor(1, thread_name_prefix="trainer-submit")
        self._receiver = ThreadPoolExecutor(1, thread_name_prefix="trainer-result")
        self._failed = threading.Event()
        self._receive_failure: str | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._submitter.shutdown(wait=True)
        self._receiver.shutdown(wait=True)
        self._http.close()

    def _submit(self, op: str, **params) -> _Future:
        batch = params.get("batch")
        if batch is not None:
            # Snapshot references now, even if the caller mutates batch before the HTTP send.
            params["batch"] = batch.to_meta()
        if params.get("optim_params") is not None:
            params["optim_params"] = dict(params["optim_params"])
        request = {"op": op, **params}
        future = _Future()
        future.set_running_or_notify_cancel()
        self._submitter.submit(self._enqueue, request, future)
        return future

    def _enqueue(self, request: dict, future: _Future) -> None:
        try:
            if self._failed.is_set():
                raise TrainerError("Session aborted after a previous failure")
            message = self._http.build_request("POST", "/requests", json=request)
        except Exception as error:
            # A local encoding error cannot have reached the server.
            future.set_exception(error)
            return
        try:
            response = self._http.send(message)
            if response.is_error:
                if response.status_code != 422:
                    self._failed.set()
                future.set_exception(TrainerError(f"Request rejected ({response.status_code}): {response.text}"))
                return
            request_id = response.json()["request_id"]
            self._receiver.submit(self._receive, request_id, request["op"], future)
        except Exception as error:
            # Never retry a potentially committed optimizer step.
            self._failed.set()
            future.set_exception(error)

    def _receive(self, request_id: str, op: str, future: _Future) -> None:
        # A failed submission may follow valid accepted requests. Only an earlier
        # failure in the ordered receiver invalidates all the results behind it.
        if self._receive_failure is not None:
            future.set_exception(TrainerError(f"Session aborted after failed result: {self._receive_failure}"))
            return
        try:
            response = self._http.get(f"/results/{request_id}", timeout=self._result_timeout)
            result = response.raise_for_status().json()
            if result.get("error"):
                raise TrainerError(result["error"])
            future.set_result(_decode(op, result["output"], self.storage))
        except Exception as error:
            self._failed.set()
            self._receive_failure = str(error)
            future.set_exception(error)

    def forward(self, batch: NeoTensorDict, loss_fn: str, **kwargs) -> TrainerFuture[ForwardBackwardOutput]:
        return self._submit("forward", batch=batch, loss_fn=loss_fn, kwargs=kwargs)

    def forward_backward(self, batch: NeoTensorDict, loss_fn: str, **kwargs) -> TrainerFuture[ForwardBackwardOutput]:
        return self._submit("forward_backward", batch=batch, loss_fn=loss_fn, kwargs=kwargs)

    def optim_step(self, optim_params: dict[str, float] | None = None) -> TrainerFuture[OptimStepResponse]:
        return self._submit("optim_step", optim_params=optim_params)

    def train_step(
        self, batch: NeoTensorDict, loss_fn: str, optim_params: dict[str, float] | None = None, **kwargs
    ) -> TrainerFuture[TrainStepOutput]:
        return self._submit("train_step", batch=batch, loss_fn=loss_fn, kwargs=kwargs, optim_params=optim_params)

    def save_checkpoint(self, global_step: int) -> TrainerFuture[SaveWeightsResponse]:
        return self._submit("save_checkpoint", global_step=global_step)
