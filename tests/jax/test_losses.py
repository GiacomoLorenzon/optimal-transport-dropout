import jax
import jax.numpy as jnp
from flax import nnx

import optimal_transport_dropout.jax as otd


def test_energy_score_prefers_exact_predictions():
    targets = jnp.array([[0.0], [1.0]])
    exact = jnp.stack((targets, targets))
    shifted = exact + 2.0
    assert otd.energy_score(exact, targets) < otd.energy_score(shifted, targets)


def test_objective_reports_its_components():
    dropout = otd.TransportedDropout(
        widths=(2,), flow_widths=(4,), integration_steps=2, rngs=nnx.Rngs(params=0)
    )
    targets = jnp.zeros((3, 1))
    predictions = jnp.ones((4, 3, 1))
    loss, metrics = otd.objective(
        predictions,
        targets,
        dropout=dropout,
        rng=jax.random.key(1),
        lambda_kin=0.25,
        num_kinetic_samples=2,
    )
    assert jnp.allclose(loss, metrics["loss"])
    assert jnp.allclose(
        loss, metrics["energy_score"] + 0.25 * metrics["kinetic_action"]
    )

