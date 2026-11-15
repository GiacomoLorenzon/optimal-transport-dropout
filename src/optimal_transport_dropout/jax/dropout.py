"""Transported dropout as a composable Flax NNX module."""

from collections.abc import Callable, Sequence
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx, struct

Array = jax.Array
IntegrationMethod = Literal["euler", "heun"]


@struct.dataclass
class TransportedMasks:
    """A sampled, stacked mask with one slice for each modulated layer."""

    values: Array
    widths: tuple[int, ...] = struct.field(pytree_node=False)

    def for_layer(self, layer: int) -> Array:
        """Return the mask slice associated with ``layer``."""
        if layer < 0 or layer >= len(self.widths):
            raise IndexError(
                f"layer must be in [0, {len(self.widths) - 1}], got {layer}."
            )
        start = sum(self.widths[:layer])
        return self.values[..., start : start + self.widths[layer]]

    def apply(self, activations: Array, *, layer: int) -> Array:
        """Multiply activations by the mask slice for ``layer``."""
        mask = self.for_layer(layer)
        if activations.shape[-1] != mask.shape[-1]:
            raise ValueError(
                "Activation width does not match the transported mask: "
                f"expected {mask.shape[-1]}, got {activations.shape[-1]}."
            )
        return activations * mask


class _VelocityNetwork(nnx.Module):
    def __init__(
        self,
        widths: Sequence[int],
        *,
        activation: Callable[[Array], Array],
        rngs: nnx.Rngs,
        dtype: jax.typing.DTypeLike,
    ) -> None:
        self.layers = nnx.List(
            [
                nnx.Linear(
                    in_features,
                    out_features,
                    kernel_init=nnx.initializers.he_normal(),
                    bias_init=nnx.initializers.zeros_init(),
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
                for in_features, out_features in zip(widths[:-1], widths[1:])
            ]
        )
        self.activation = activation

    def __call__(self, x: Array) -> Array:
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)


class TransportedDropout(nnx.Module):
    """Learn a transport flow over relaxed dropout masks.

    Args:
        widths: Feature width at each location where a mask will be applied.
        latent_dim: Dimension of the transported latent state. Defaults to the
            total number of masked neurons. When different, a learned linear
            lifting maps the transported latent logits to mask logits.
        flow_widths: Hidden widths of the velocity-field MLP.
        p: Bernoulli probability of the initial Concrete distribution.
        temperature: Temperature of the Concrete relaxation.
        integration_steps: Number of fixed ODE integration steps on ``[0, 1]``.
        integration_method: Either ``"euler"`` or ``"heun"``.
        rngs: Flax NNX random streams used to initialize the velocity network.
    """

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
        activation: Callable[[Array], Array] = nnx.gelu,
        rngs: nnx.Rngs,
        dtype: jax.typing.DTypeLike = jnp.float32,
    ) -> None:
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
            rngs=rngs,
            dtype=dtype,
        )
        self.lifting = (
            nnx.Linear(
                self.latent_dim,
                self.mask_dim,
                kernel_init=nnx.initializers.lecun_normal(),
                bias_init=nnx.initializers.zeros_init(),
                dtype=dtype,
                param_dtype=dtype,
                rngs=rngs,
            )
            if self.latent_dim != self.mask_dim
            else None
        )

    def sample_initial_logits(self, rng: Array) -> Array:
        """Draw one logit-space sample from the Concrete distribution."""
        uniform = jax.random.uniform(rng, (self.latent_dim,), minval=0.0, maxval=1.0)
        eps = jnp.asarray(1e-6, dtype=uniform.dtype)
        uniform = jnp.clip(uniform, eps, 1.0 - eps)
        base_logit = jnp.log(self.p) - jnp.log1p(-self.p)
        return (base_logit + jnp.log(uniform) - jnp.log1p(-uniform)) / self.temperature

    def velocity(self, time: Array | float, logits: Array) -> Array:
        """Evaluate the learned logit-space velocity field."""
        masks = jax.nn.sigmoid(logits)
        time_array = jnp.asarray(time, dtype=masks.dtype).reshape(1)
        return self.velocity_network(jnp.concatenate((masks, time_array), axis=-1))

    def _integrate(
        self, initial_logits: Array, *, with_action: bool
    ) -> tuple[Array, Array]:
        dt = 1.0 / self.integration_steps

        def step(logits: Array, index: Array) -> tuple[Array, Array]:
            time = index / self.integration_steps
            velocity_1 = self.velocity(time, logits)
            mask_1 = jax.nn.sigmoid(logits)
            mask_velocity_1 = mask_1 * (1.0 - mask_1) * velocity_1

            if self.integration_method == "euler":
                next_logits = logits + dt * velocity_1
                action = 0.5 * dt * jnp.sum(mask_velocity_1**2)
            else:
                predicted_logits = logits + dt * velocity_1
                velocity_2 = self.velocity(time + dt, predicted_logits)
                mask_2 = jax.nn.sigmoid(predicted_logits)
                mask_velocity_2 = mask_2 * (1.0 - mask_2) * velocity_2
                next_logits = logits + 0.5 * dt * (velocity_1 + velocity_2)
                action = (
                    0.25
                    * dt
                    * (jnp.sum(mask_velocity_1**2) + jnp.sum(mask_velocity_2**2))
                )
            return next_logits, action if with_action else jnp.asarray(0.0)

        final_logits, action_terms = jax.lax.scan(
            step, initial_logits, jnp.arange(self.integration_steps)
        )
        mask_logits = final_logits if self.lifting is None else self.lifting(final_logits)
        final_masks = jnp.clip(jax.nn.sigmoid(mask_logits), 1e-6, 1.0 - 1e-6)
        return final_masks, jnp.sum(action_terms)

    def sample(self, rng: Array) -> TransportedMasks:
        """Sample and transport a mask for every configured layer."""
        masks, _ = self._integrate(self.sample_initial_logits(rng), with_action=False)
        return TransportedMasks(values=masks, widths=self.widths)

    def kinetic_action(self, initial_logits: Array) -> Array:
        """Compute the discretized Benamou--Brenier action of one path."""
        _, action = self._integrate(initial_logits, with_action=True)
        return action

    def kinetic_loss(self, rng: Array, *, num_samples: int = 1) -> Array:
        """Monte Carlo estimate of the mean kinetic action."""
        if num_samples < 1:
            raise ValueError("num_samples must be positive.")
        keys = jax.random.split(rng, num_samples)
        return jnp.mean(
            jax.vmap(lambda key: self.kinetic_action(self.sample_initial_logits(key)))(
                keys
            )
        )
