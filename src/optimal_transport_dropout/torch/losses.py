"""Predictive and regularized objectives for the PyTorch backend."""

from typing import TypedDict

import torch
from torch import Tensor

from .dropout import TransportedDropout


class ObjectiveMetrics(TypedDict):
    loss: Tensor
    energy_score: Tensor
    kinetic_action: Tensor


def energy_score(predictions: Tensor, targets: Tensor, *, eps: float = 1e-8) -> Tensor:
    if predictions.ndim != targets.ndim + 1:
        raise ValueError(
            "predictions must have exactly one more dimension than targets; "
            f"got predictions.shape={tuple(predictions.shape)} and "
            f"targets.shape={tuple(targets.shape)}."
        )
    if predictions.shape[1:] != targets.shape:
        raise ValueError(
            "predictions after the sample axis must match targets; "
            f"got {tuple(predictions.shape[1:])} and {tuple(targets.shape)}."
        )
    num_samples = predictions.shape[0]
    if num_samples < 1:
        raise ValueError("predictions must contain at least one sample.")

    predictions = predictions.movedim(0, 1).reshape(targets.shape[0], num_samples, -1)
    targets = targets.reshape(targets.shape[0], -1)
    first_term = (
        (predictions - targets[:, None, :]).square().sum(-1) + eps
    ).sqrt().mean(1)
    differences = predictions[:, :, None, :] - predictions[:, None, :, :]
    distances = (differences.square().sum(-1) + eps).sqrt()
    off_diagonal = distances.sum((1, 2)) - distances.diagonal(dim1=1, dim2=2).sum(1)
    second_term = (
        off_diagonal / (num_samples * (num_samples - 1))
        if num_samples > 1
        else 0.0
    )
    return (first_term - 0.5 * second_term).mean()


def objective(
    predictions: Tensor,
    targets: Tensor,
    *,
    dropout: TransportedDropout,
    generator: torch.Generator | None = None,
    lambda_kin: float = 1e-6,
    num_kinetic_samples: int = 1,
) -> tuple[Tensor, ObjectiveMetrics]:
    score = energy_score(predictions, targets)
    action = dropout.kinetic_loss(generator, num_samples=num_kinetic_samples)
    loss = score + lambda_kin * action
    return loss, {"loss": loss, "energy_score": score, "kinetic_action": action}
