import torch

import optimal_transport_dropout.torch as otd


def test_energy_score_prefers_exact_predictions_and_has_gradients():
    targets = torch.tensor([[0.0], [1.0]])
    exact = torch.stack((targets, targets)).requires_grad_()
    shifted = exact.detach() + 2.0
    score = otd.energy_score(exact, targets)
    assert score < otd.energy_score(shifted, targets)
    score.backward()
    assert exact.grad is not None


def test_objective_reports_its_components():
    dropout = otd.TransportedDropout(
        widths=(2,), flow_widths=(4,), integration_steps=2
    )
    targets = torch.zeros(3, 1)
    predictions = torch.ones(4, 3, 1, requires_grad=True)
    loss, metrics = otd.objective(
        predictions,
        targets,
        dropout=dropout,
        generator=torch.Generator().manual_seed(1),
        lambda_kin=0.25,
        num_kinetic_samples=2,
    )
    assert torch.allclose(loss, metrics["loss"])
    assert torch.allclose(
        loss, metrics["energy_score"] + 0.25 * metrics["kinetic_action"]
    )
