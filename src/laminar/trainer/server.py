# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Single-process FIFO for a single Trainer session. No tensor payloads or model imports."""

from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import secrets
from ipaddress import ip_address
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .validation import validate_optim_params, validate_options

_RESULT_HEARTBEAT_SECONDS = 15


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)

    op: Literal["forward", "forward_backward", "train_step", "optim_step", "save_checkpoint"]
    batch: dict | None = None
    loss_fn: str | None = None
    kwargs: dict[str, float | None] = Field(default_factory=dict)
    optim_params: dict[str, float] | None = None
    global_step: int | None = Field(default=None, ge=0)


class Result(BaseModel):
    request_id: str
    output: dict | None = None
    error: str | None = None


def create_app(poll_seconds: float = 10.0, worker_timeout: float = 1800) -> FastAPI:
    if not 0 < poll_seconds < 60 or not 0 < worker_timeout < math.inf:
        raise ValueError("poll_seconds must be in (0, 60) and worker_timeout must be positive and finite")
    token = os.getenv("LAMINAR_TRAINER_TOKEN")

    async def authorize(authorization: str = Header(default="")):
        if token and not secrets.compare_digest(authorization, f"Bearer {token}"):
            raise HTTPException(401, "Invalid trainer token")

    app = FastAPI(dependencies=[Depends(authorize)])
    queue = asyncio.Queue()
    pending: dict[str, asyncio.Future] = {}
    polling = asyncio.Lock()
    active: str | None = None
    failed: str | None = None
    watchdog: asyncio.TimerHandle | None = None

    def abort(reason: str):
        nonlocal active, failed
        failed = reason
        active = None
        # A lost worker may have applied an update already. Do not reissue its command.
        for future in pending.values():
            if not future.done():
                future.set_result({"error": f"Aborted: {reason}"})
        while not queue.empty():
            queue.get_nowait()

    def watch_head():
        nonlocal watchdog
        watchdog = asyncio.get_running_loop().call_later(worker_timeout, abort, "Worker result timed out")

    @app.post("/requests", status_code=202)
    async def submit(request: Request):
        if failed:
            raise HTTPException(409, f"Session aborted: {failed}")
        try:
            if request.op in ("forward", "forward_backward", "train_step"):
                if not request.batch or not request.loss_fn:
                    raise ValueError(f"{request.op} requires batch and loss_fn")
                validate_options(request.loss_fn, request.kwargs)
                request.kwargs = {key: value for key, value in request.kwargs.items() if value is not None}
            if request.op in ("optim_step", "train_step"):
                validate_optim_params(request.optim_params)
            if request.op == "save_checkpoint" and request.global_step is None:
                raise ValueError("save_checkpoint requires global_step")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        request_id = uuid4().hex
        pending[request_id] = asyncio.get_running_loop().create_future()
        queue.put_nowait({"request_id": request_id, **request.model_dump()})
        if watchdog is None:
            watch_head()
        return {"request_id": request_id}

    @app.get("/results/{request_id}")
    async def collect(request_id: str):
        future = pending.get(request_id)
        if future is None:
            raise HTTPException(404, "Unknown request")

        async def stream_result():
            # A newline is valid leading JSON whitespace. asyncio.wait leaves
            # the shared future intact if the reader disconnects or times out.
            while not future.done():
                done, _ = await asyncio.wait([future], timeout=_RESULT_HEARTBEAT_SECONDS)
                if not done:
                    yield b"\n"
            pending.pop(request_id, None)
            yield JSONResponse(future.result()).body

        return StreamingResponse(stream_result(), media_type="application/json", headers={"X-Accel-Buffering": "no"})

    @app.post("/internal/next")
    async def next_command():
        nonlocal active
        if failed or active is not None or polling.locked():
            raise HTTPException(409, "Session aborted or another command in flight")
        async with polling:
            try:
                command = await asyncio.wait_for(queue.get(), timeout=poll_seconds)
            except TimeoutError:
                return None  # Idle tick: keep all ranks participating in Gloo broadcasts.
            if failed:
                raise HTTPException(409, "Session aborted")
            active = command["request_id"]
            return command

    @app.post("/internal/result")
    async def finish(result: Result):
        nonlocal active, watchdog
        if result.request_id != active:
            raise HTTPException(409, "Unexpected result ID")
        if bool(result.error) == (result.output is not None):
            raise HTTPException(422, "Supply exactly one of output or error")
        pending[active].set_result(result.model_dump())
        watchdog.cancel()
        watchdog = None
        active = None
        if result.error:
            abort(f"{result.request_id}: {result.error}")
        elif not queue.empty():
            watch_head()
        return {"ok": True}

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--worker-timeout", type=float, default=1800)
    args = parser.parse_args()
    try:
        loopback = ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host.lower() == "localhost"
    if not loopback and not os.getenv("LAMINAR_TRAINER_TOKEN"):
        logging.warning(
            "Trainer client and worker endpoints on %s are unauthenticated. "
            "Set LAMINAR_TRAINER_TOKEN before accepting remote requests.",
            args.host,
        )
    app = create_app(poll_seconds=args.poll_seconds, worker_timeout=args.worker_timeout)
    uvicorn.run(app, host=args.host, port=args.port, access_log=False, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
