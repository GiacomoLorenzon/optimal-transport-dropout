"""Self-contained bimodal regression experiment using OTD."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import optimal_transport_dropout as otd


def bimodal_dataset(
    *,
    num_points: int = 32,
    noise: float = 0.0,
    split_width: float = 12.0,
    split_amplitude: float = 0.15,
    rng: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    x = jnp.linspace(-1.0, 1.0, num_points)
    baseline = x**3
    separation = split_amplitude * jnp.exp(-split_width * x**2)
    inputs = jnp.concatenate((x, x)).reshape(-1, 1)
    targets = jnp.concatenate(
        (baseline - separation, baseline + separation)
    ).reshape(-1, 1)
    if noise > 0.0:
        targets = targets + noise * jax.random.normal(rng, targets.shape)
    return inputs, jnp.tanh(targets)


class BimodalMLP(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs) -> None:
        self.hidden_1 = nnx.Linear(1, 32, rngs=rngs)
        self.hidden_2 = nnx.Linear(32, 32, rngs=rngs)
        self.output = nnx.Linear(32, 1, rngs=rngs)
        self.dropout = otd.TransportedDropout(
            widths=(32, 32),
            flow_widths=(16, 16),
            p=0.5,
            temperature=1.0,
            integration_method="heun",
            integration_steps=4,
            rngs=rngs,
        )

    def __call__(self, x: jax.Array, *, rng: jax.Array) -> jax.Array:
        masks = self.dropout.sample(rng)
        x = masks.apply(nnx.gelu(self.hidden_1(x)), layer=0)
        x = masks.apply(nnx.gelu(self.hidden_2(x)), layer=1)
        return self.output(x)


@nnx.jit
def train_step(
    model: BimodalMLP,
    optimizer: nnx.Optimizer,
    x: jax.Array,
    y: jax.Array,
    rng: jax.Array,
) -> dict[str, jax.Array]:
    prediction_key, kinetic_key = jax.random.split(rng)
    prediction_keys = jax.random.split(prediction_key, 16)

    def loss_fn(model: BimodalMLP):
        predictions = jax.vmap(lambda key: model(x, rng=key))(prediction_keys)
        return otd.objective(
            predictions,
            y,
            dropout=model.dropout,
            rng=kinetic_key,
            lambda_kin=1e-5,
            num_kinetic_samples=2,
        )

    (_, metrics), gradients = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, gradients)
    return metrics


@nnx.jit
def evaluate(
    model: BimodalMLP,
    x: jax.Array,
    y: jax.Array,
    prediction_keys: jax.Array,
) -> jax.Array:
    predictions = jax.vmap(lambda key: model(x, rng=key))(prediction_keys)
    return otd.energy_score(predictions, y)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10_000)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/bimodal"))
    parser.add_argument("--print-every", type=int, default=1_000)
    parser.add_argument(
        "--plot", action="store_true", help="Save a PDF plot (requires matplotlib)."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    x, y = bimodal_dataset(rng=jax.random.key(3))
    x_validation, y_validation = bimodal_dataset(
        num_points=128, rng=jax.random.key(6)
    )
    model = BimodalMLP(rngs=nnx.Rngs(params=2))
    optimizer = nnx.Optimizer(
        model,
        optax.adamw(args.learning_rate, weight_decay=1e-6),
        wrt=nnx.Param,
    )

    training_key = jax.random.key(args.seed)
    validation_keys = jax.random.split(jax.random.key(args.seed + 2), 16)
    epochs = []
    objective_history = []
    training_loss_history = []
    validation_loss_history = []
    kinetic_action_history = []
    metrics = None
    validation_loss = None
    for epoch in range(1, args.epochs + 1):
        training_key, step_key = jax.random.split(training_key)
        metrics = train_step(model, optimizer, x, y, step_key)
        validation_loss = evaluate(
            model, x_validation, y_validation, validation_keys
        )
        epochs.append(epoch)
        objective_history.append(float(metrics["loss"]))
        training_loss_history.append(float(metrics["energy_score"]))
        validation_loss_history.append(float(validation_loss))
        kinetic_action_history.append(float(metrics["kinetic_action"]))
        if epoch == 1 or epoch % args.print_every == 0 or epoch == args.epochs:
            print(
                f"epoch={epoch:5d} loss={float(metrics['loss']):.6f} "
                f"train_es={float(metrics['energy_score']):.6f} "
                f"validation_es={float(validation_loss):.6f} "
                f"kinetic_action={float(metrics['kinetic_action']):.6f}"
            )

    assert metrics is not None and validation_loss is not None
    x_plot = jnp.linspace(-1.1, 1.1, 300).reshape(-1, 1)
    sample_keys = jax.random.split(jax.random.key(args.seed + 1), 128)
    predictions = jax.vmap(lambda key: model(x_plot, rng=key))(sample_keys)
    np.savez(
        args.output_dir / "predictions.npz",
        x_train=np.asarray(x),
        y_train=np.asarray(y),
        x_plot=np.asarray(x_plot),
        predictions=np.asarray(predictions),
    )
    np.savez(
        args.output_dir / "training_history.npz",
        epoch=np.asarray(epochs),
        objective=np.asarray(objective_history),
        training_loss=np.asarray(training_loss_history),
        validation_loss=np.asarray(validation_loss_history),
        kinetic_action=np.asarray(kinetic_action_history),
    )

    result = {
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "lambda_kin": 1e-5,
        "seed": args.seed,
        "validation_energy_score": float(validation_loss),
        **{name: float(value) for name, value in metrics.items()},
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )

    if args.plot:
        import matplotlib.pyplot as plt

        prediction_array = np.asarray(predictions).squeeze(-1)
        plt.scatter(np.asarray(x), np.asarray(y), s=18, color="black", label="data")
        plt.plot(np.asarray(x_plot), prediction_array.T, alpha=0.05, color="tab:blue")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.tight_layout()
        plt.savefig(args.output_dir / "predictions.pdf")
        plt.close()

        plt.loglog(
            epochs,
            training_loss_history,
            label="Training Energy Score",
        )
        plt.loglog(
            epochs,
            validation_loss_history,
            label="Validation Energy Score",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.output_dir / "losses.pdf")
        plt.close()


if __name__ == "__main__":
    main()
