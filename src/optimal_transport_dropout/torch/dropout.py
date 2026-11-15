"""Transported dropout as a composable PyTorch module."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

IntegrationMethod = Literal["euler", "heun"]


@dataclass(frozen=True)
class TransportedMasks:
    """A sampled, concatenated mask with one slice per modulated layer."""

    values: Tensor
    widths: tuple[int, ...]

    def for_layer(self, layer: int) -> Tensor:
        if layer < 0 or layer >= len(self.widths):
            raise IndexError(
                f"layer must be in [0, {len(self.widths) - 1}], got {layer}."
            )
        start = sum(self.widths[:layer])
        return self.values[..., start : start + self.widths[layer]]

    def apply(self, activations: Tensor, *, layer: int) -> Tensor:
        mask = self.for_layer(layer)
        if activations.shape[-1] != mask.shape[-1]:
            raise ValueError(
                "Activation width does not match the transported mask: "
                f"expected {mask.shape[-1]}, got {activations.shape[-1]}."
            )
        return activations * mask


class _VelocityNetwork(nn.Module):
    def __init__(
        self,
        widths: Sequence[int],
        *,
        activation: Callable[[Tensor], Tensor],
        dtype: torch.dtype,
        device: torch.device | str | None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Linear(a, b, dtype=dtype, device=device)
            for a, b in zip(widths[:-1], widths[1:])
        )
        self.activation = activation
        for layer in self.layers:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)


class TransportedDropout(nn.Module):
    """Learn a transport flow over relaxed dropout masks."""

    def __init__(
        self,
        widths: Sequence[int],
        *,
        flow_widths: Sequence[int],
        latent_dim: int | None = None,
        p: float = 0.5,
        temperature: float = 1.0,
        integration_steps: int = 4,
        integration_method: IntegrationMethod = "euler",
        activation: Callable[[Tensor], Tensor] = torch.nn.functional.gelu,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        widths = tuple(int(width) for width in widths)
        flow_widths = tuple(int(width) for width in flow_widths)
        if not widths or any(width <= 0 for width in widths):
            raise ValueError("widths must contain positive integers.")
        if any(width <= 0 for width in flow_widths):
            raise ValueError("flow_widths must contain positive integers.")
        if not 0.0 < p < 1.0:
            raise ValueError("p must be in (0, 1).")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive.")
        if integration_steps < 1:
            raise ValueError("integration_steps must be positive.")
        method = integration_method.lower()
        if method not in ("euler", "heun"):
            raise ValueError("integration_method must be 'euler' or 'heun'.")

        self.widths = widths
        self.mask_dim = sum(widths)
        self.latent_dim = self.mask_dim if latent_dim is None else int(latent_dim)
        if self.latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        self.p = float(p)
        self.temperature = float(temperature)
        self.integration_steps = int(integration_steps)
        self.integration_method = method
        self.velocity_network = _VelocityNetwork(
            (self.latent_dim + 1, *flow_widths, self.latent_dim),
            activation=activation,
            dtype=dtype,
            device=device,
        )
        self.lifting = None
        if self.latent_dim != self.mask_dim:
            self.lifting = nn.Linear(
                self.latent_dim, self.mask_dim, dtype=dtype, device=device
            )
            nn.init.kaiming_normal_(self.lifting.weight, nonlinearity="linear")
            nn.init.zeros_(self.lifting.bias)

    @property
    def _reference(self) -> Tensor:
        return self.velocity_network.layers[0].weight

    def sample_initial_logits(self, generator: torch.Generator | None = None) -> Tensor:
        uniform = torch.rand(
            self.latent_dim,
            dtype=self._reference.dtype,
            device=self._reference.device,
            generator=generator,
        ).clamp(1e-6, 1.0 - 1e-6)
        base_logit = torch.logit(uniform.new_tensor(self.p))
        return (base_logit + torch.logit(uniform)) / self.temperature

    def velocity(self, time: Tensor | float, logits: Tensor) -> Tensor:
        masks = logits.sigmoid()
        time_tensor = masks.new_tensor(time).reshape(1)
        return self.velocity_network(torch.cat((masks, time_tensor), dim=-1))

    def _integrate(
        self, initial_logits: Tensor, *, with_action: bool
    ) -> tuple[Tensor, Tensor]:
        logits = initial_logits
        action = logits.new_zeros(())
        dt = 1.0 / self.integration_steps
        for index in range(self.integration_steps):
            time = index / self.integration_steps
            velocity_1 = self.velocity(time, logits)
            mask_1 = logits.sigmoid()
            mask_velocity_1 = mask_1 * (1.0 - mask_1) * velocity_1
            if self.integration_method == "euler":
                logits = logits + dt * velocity_1
                if with_action:
                    action = action + 0.5 * dt * mask_velocity_1.square().sum()
            else:
                predicted_logits = logits + dt * velocity_1
                velocity_2 = self.velocity(time + dt, predicted_logits)
                mask_2 = predicted_logits.sigmoid()
                mask_velocity_2 = mask_2 * (1.0 - mask_2) * velocity_2
                logits = logits + 0.5 * dt * (velocity_1 + velocity_2)
                if with_action:
                    action = action + 0.25 * dt * (
                        mask_velocity_1.square().sum() + mask_velocity_2.square().sum()
                    )
        mask_logits = logits if self.lifting is None else self.lifting(logits)
        return mask_logits.sigmoid().clamp(1e-6, 1.0 - 1e-6), action

    def sample(self, generator: torch.Generator | None = None) -> TransportedMasks:
        masks, _ = self._integrate(
            self.sample_initial_logits(generator), with_action=False
        )
        return TransportedMasks(values=masks, widths=self.widths)

    def kinetic_action(self, initial_logits: Tensor) -> Tensor:
        return self._integrate(initial_logits, with_action=True)[1]

    def kinetic_loss(
        self, generator: torch.Generator | None = None, *, num_samples: int = 1
    ) -> Tensor:
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        actions = [
            self.kinetic_action(self.sample_initial_logits(generator))
            for _ in range(num_samples)
        ]
        return torch.stack(actions).mean()
