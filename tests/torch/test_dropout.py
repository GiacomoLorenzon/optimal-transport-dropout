import pytest
import torch

import optimal_transport_dropout.torch as otd


def make_dropout(method="heun"):
    torch.manual_seed(0)
    return otd.TransportedDropout(
        widths=(3, 2),
        flow_widths=(8,),
        integration_steps=2,
        integration_method=method,
    )


def test_numerical_defaults():
    dropout = otd.TransportedDropout(widths=(32, 32), flow_widths=(16, 16))
    assert dropout.widths == (32, 32)
    assert dropout.latent_dim == dropout.mask_dim == 64
    assert dropout.lifting is None
    assert dropout.integration_method == "euler"


@pytest.mark.parametrize("method", ["euler", "heun"])
def test_sample_is_reproducible_bounded_and_differentiable(method):
    dropout = make_dropout(method)
    first_generator = torch.Generator().manual_seed(1)
    second_generator = torch.Generator().manual_seed(1)
    first = dropout.sample(first_generator)
    second = dropout.sample(second_generator)
    assert first.values.shape == (5,)
    assert torch.equal(first.values, second.values)
    assert torch.all((first.values > 0.0) & (first.values < 1.0))
    first.values.sum().backward()
    assert all(parameter.grad is not None for parameter in dropout.parameters())


def test_masks_are_applied_per_layer():
    masks = otd.TransportedMasks(torch.arange(5.0), widths=(3, 2))
    assert torch.equal(masks.apply(torch.ones(4, 3), layer=0)[0], torch.arange(3.0))
    assert torch.equal(masks.for_layer(1), torch.tensor([3.0, 4.0]))
    with pytest.raises(ValueError, match="Activation width"):
        masks.apply(torch.ones(4, 4), layer=0)


def test_different_latent_dimension_is_lifted():
    dropout = otd.TransportedDropout(
        widths=(3, 2), latent_dim=2, flow_widths=(8,)
    )
    assert dropout.sample_initial_logits().shape == (2,)
    assert dropout.sample().values.shape == (5,)
    assert dropout.lifting is not None


def test_kinetic_loss_is_scalar_nonnegative_and_differentiable():
    dropout = make_dropout()
    loss = dropout.kinetic_loss(torch.Generator().manual_seed(2), num_samples=3)
    assert loss.shape == ()
    assert torch.isfinite(loss) and loss >= 0.0
    loss.backward()
    assert all(parameter.grad is not None for parameter in dropout.parameters())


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
        otd.TransportedDropout(flow_widths=(8,), **kwargs)
