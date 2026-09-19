"""Predictive and regularized objectives for transported dropout."""

from typing import TypedDict

import jax
import jax.numpy as jnp

from .dropout import TransportedDropout

Array = jax.Array


class ObjectiveMetrics(TypedDict):
    loss: Array
    energy_score: Array
    kinetic_action: Array


def energy_score(predictions: Array, targets: Array, *, eps: float = 1e-8) -> Array:
    """Compute the sample Energy Score.

    ``predictions`` must have shape ``(num_samples, *targets.shape)``. The first
    target dimension is interpreted as the observation/batch dimension and all
    remaining dimensions form one multivariate event.
    """
    if predictions.ndim != targets.ndim + 1:
        raise ValueError(
            "predictions must have exactly one more dimension than targets; "
            f"got {predictions.shape=} and {targets.shape=}."
        )
    if predictions.shape[1:] != targets.shape:
        raise ValueError(
            "predictions after the sample axis must match targets; "
            f"got {predictions.shape[1:]} and {targets.shape}."
        )
    num_samples = predictions.shape[0]
    if num_samples < 1:
        raise ValueError("predictions must contain at least one sample.")

    predictions = jnp.moveaxis(predictions, 0, 1)
    predictions = predictions.reshape(predictions.shape[0], num_samples, -1)
    targets = targets.reshape(targets.shape[0], -1)
    epsilon = jnp.asarray(eps, dtype=predictions.dtype)

    sample_target_distance = jnp.sqrt(
        jnp.sum((predictions - targets[:, None, :]) ** 2, axis=-1) + epsilon
    )
    first_term = jnp.mean(sample_target_distance, axis=1)

    pairwise_difference = (
        predictions[:, :, None, :] - predictions[:, None, :, :]
    )
    pairwise_distance = jnp.sqrt(
        jnp.sum(pairwise_difference**2, axis=-1) + epsilon
    )
    diagonal = jnp.diagonal(pairwise_distance, axis1=1, axis2=2)
    off_diagonal_sum = jnp.sum(pairwise_distance, axis=(1, 2)) - jnp.sum(
        diagonal, axis=1
    )
    denominator = max(num_samples * (num_samples - 1), 1)
    second_term = jnp.where(
        num_samples > 1, off_diagonal_sum / denominator, 0.0
    )
    return jnp.mean(first_term - 0.5 * second_term)


def objective(
    predictions: Array,
    targets: Array,
    *,
    dropout: TransportedDropout,
    rng: Array,
    lambda_kin: float = 1e-6,
    num_kinetic_samples: int = 1,
) -> tuple[Array, ObjectiveMetrics]:
    """Combine the Energy Score with OTD kinetic regularization."""
    score = energy_score(predictions, targets)
    action = dropout.kinetic_loss(rng, num_samples=num_kinetic_samples)
    loss = score + lambda_kin * action
    return loss, {
        "loss": loss,
        "energy_score": score,
        "kinetic_action": action,
    }

