# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Public Trainer API. No Megatron, verl, or Tinker imports."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, Literal, Protocol

from laminar.data import NeoTensorDict


class TrainerFuture[T](Protocol):
    def result(self, timeout: float | None = None) -> T: ...
    def __await__(self) -> Generator[Any, None, T]: ...


class ForwardBackwardOutput(Protocol):
    loss_fn_output_type: str
    loss_fn_outputs: NeoTensorDict
    metrics: dict[str, float]


class OptimStepResponse(Protocol):
    metrics: dict[str, float] | None


class TrainStepOutput(Protocol):
    metrics: dict[str, float]
    skipped_iter: bool


class SaveWeightsResponse(Protocol):
    path: str
    type: Literal["save_weights"] | None


class Trainer(Protocol):
    def forward(self, batch: NeoTensorDict, loss_fn: str, **kwargs) -> TrainerFuture[ForwardBackwardOutput]: ...

    def forward_backward(
        self, batch: NeoTensorDict, loss_fn: str, **kwargs
    ) -> TrainerFuture[ForwardBackwardOutput]: ...

    def optim_step(self, optim_params: dict[str, float] | None = None) -> TrainerFuture[OptimStepResponse]: ...

    def train_step(
        self, batch: NeoTensorDict, loss_fn: str, optim_params: dict[str, float] | None = None, **kwargs
    ) -> TrainerFuture[TrainStepOutput]: ...

    def save_checkpoint(self, global_step: int) -> TrainerFuture[SaveWeightsResponse]: ...
