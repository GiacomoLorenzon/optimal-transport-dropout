import jax
import jax.numpy as jnp
import pytest
from flax import nnx

import optimal_transport_dropout.jax as otd


def make_dropout(method="heun"):
    return otd.TransportedDropout(
        widths=(3, 2),
        flow_widths=(8,),
        integration_steps=2,
        integration_method=method,
        rngs=nnx.Rngs(params=0),
    )


def test_numerical_defaults():
    dropout = otd.TransportedDropout(
        widths=(32, 32), flow_widths=(16, 16), rngs=nnx.Rngs(params=0)
    )

    assert dropout.widths == (32, 32)
    assert dropout.latent_dim == dropout.mask_dim == 64
    assert dropout.lifting is None
    assert dropout.temperature == 1.0
    assert dropout.integration_steps == 4
    assert dropout.integration_method == "euler"


def test_structural_widths_are_required():
    with pytest.raises(TypeError):
        otd.TransportedDropout(rngs=nnx.Rngs(params=0))

    with pytest.raises(TypeError):
        otd.TransportedDropout(widths=(3,), rngs=nnx.Rngs(params=0))


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_sample_is_reproducible_and_bounded(method):
    dropout = make_dropout(method)
    key = jax.random.key(1)
    first = dropout.sample(key)
    second = dropout.sample(key)

    assert first.values.shape == (5,)
    assert jnp.array_equal(first.values, second.values)
    assert jnp.all((first.values > 0.0) & (first.values < 1.0))


def test_masks_are_applied_per_layer():
    masks = otd.TransportedMasks(jnp.arange(5.0), widths=(3, 2))
    assert jnp.array_equal(masks.apply(jnp.ones((4, 3)), layer=0)[0], jnp.arange(3.0))
    assert jnp.array_equal(masks.for_layer(1), jnp.array([3.0, 4.0]))

    with pytest.raises(ValueError, match="Activation width"):
        masks.apply(jnp.ones((4, 4)), layer=0)


def test_different_latent_dimension_is_lifted_to_mask_dimension():
    dropout = otd.TransportedDropout(
        widths=(3, 2),
        latent_dim=2,
        flow_widths=(8,),
        rngs=nnx.Rngs(params=0),
    )

    assert dropout.latent_dim == 2
    assert dropout.mask_dim == 5
    assert dropout.lifting is not None
    assert dropout.sample_initial_logits(jax.random.key(0)).shape == (2,)
    assert dropout.sample(jax.random.key(1)).values.shape == (5,)


def test_kinetic_loss_is_scalar_and_nonnegative():
    loss = make_dropout().kinetic_loss(jax.random.key(2), num_samples=3)
    assert loss.shape == ()
    assert jnp.isfinite(loss)
    assert loss >= 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"widths": ()},
        {"widths": (3,), "p": 1.0},
        {"widths": (3,), "temperature": 0.0},
        {"widths": (3,), "integration_steps": 0},
        {"widths": (3,), "integration_method": "rk4"},
        {"widths": (3,), "latent_dim": 0},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        otd.TransportedDropout(
            flow_widths=(8,), rngs=nnx.Rngs(params=0), **kwargs
        )
