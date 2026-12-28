# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Backend-independent Trainer API and client."""

from .api import (
    ForwardBackwardOutput,
    OptimStepResponse,
    SaveWeightsResponse,
    Trainer,
    TrainerFuture,
    TrainStepOutput,
)
from .client import TrainerClient, TrainerError

__all__ = [
    "ForwardBackwardOutput",
    "OptimStepResponse",
    "SaveWeightsResponse",
    "Trainer",
    "TrainerClient",
    "TrainerError",
    "TrainerFuture",
    "TrainStepOutput",
]
