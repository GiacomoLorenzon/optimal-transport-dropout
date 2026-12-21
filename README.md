<h1>
  <img src="docs/assets/icon.png" alt="Optimal Transport Dropout logo" height="72" align="center">
  Optimal Transport Dropout
</h1>

Optimal Transport Dropout (OTD) learns a transport flow over relaxed dropout
masks. It provides native, independent backends for
[JAX/Flax NNX](https://flax.readthedocs.io/) and
[PyTorch](https://pytorch.org/) without prescribing the network architecture or
training loop.

This research release contains the OTD mechanism, its loss functions,
and one self-contained bimodal regression example.

**Accepted at ICLR 2027** · [OpenReview](https://openreview.net/forum?id=ihJ6kbn2DV) · [PDF](https://openreview.net/pdf?id=ihJ6kbn2DV) · [arXiv](https://arxiv.org/abs/2609.33377) · [Citation](#citation)

*Optimal Transport Dropout for Structured Predictive Uncertainty*<br>
Giacomo Lorenzon and Francesco Regazzoni

For the model formulation, mathematical details, and complete API reference,
see the [technical documentation](docs/index.md).

## Installation

From the repository root:

Choose one or both backends:

```bash
python -m pip install -e ".[jax]"
python -m pip install -e ".[torch]"
python -m pip install -e ".[jax,torch]"
```

To run the example and tests:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The supported dependency range is tested in CI on Python 3.11--3.13 and on
Linux, macOS, and Windows. To reproduce the exact CPU-only environment used by
the test suite:

```bash
python -m pip install -c constraints/tested-cpu.txt -e ".[example,test]"
python -m pytest
```

The constraints file pins the CPU build of `jaxlib` and must not be used for
accelerator installations. JAX accelerator support is platform-specific: first
install the appropriate CUDA or TPU build from the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html), then
install this package normally. The package intentionally depends on `jax`, not
directly on `jaxlib`, so it does not override the selected accelerator build.

## Use OTD in your own network

```python
import jax
import jax.numpy as jnp
from flax import nnx
import optimal_transport_dropout.jax as otd


class MyNetwork(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
        self.linear_1 = nnx.Linear(1, 32, rngs=rngs)
        self.linear_2 = nnx.Linear(32, 32, rngs=rngs)
        self.output = nnx.Linear(32, 1, rngs=rngs)
        self.dropout = otd.TransportedDropout(
            widths=(32, 32), flow_widths=(16, 16), rngs=rngs
        )

    def __call__(self, x, *, rng):
        masks = self.dropout.sample(rng)
        x = masks.apply(nnx.gelu(self.linear_1(x)), layer=0)
        x = masks.apply(nnx.gelu(self.linear_2(x)), layer=1)
        return self.output(x)


model = MyNetwork(rngs=nnx.Rngs(params=0))
x = jnp.linspace(-1, 1, 64).reshape(-1, 1)
keys = jax.random.split(jax.random.key(1), 16)
predictions = jax.vmap(lambda key: model(x, rng=key))(keys)

# In a training loss, targets has shape (64, 1) and predictions (16, 64, 1).
loss, metrics = otd.objective(
    predictions,
    targets,
    dropout=model.dropout,
    rng=jax.random.key(2),
    lambda_kin=1e-6,
    num_kinetic_samples=2,
)
```

The objective is simply the Energy Score plus kinetic regularization:

```python
loss = (
    otd.energy_score(predictions, targets)
    + lambda_kin * model.dropout.kinetic_loss(
        regularization_key, num_samples=2
    )
)
```

Keeping these terms available separately makes it possible to replace the
Energy Score with another predictive loss while retaining OTD.

## PyTorch backend

The PyTorch backend has the same model and loss API, with native generators and
autograd semantics:

```python
import torch
from torch import nn
import optimal_transport_dropout.torch as otd


class MyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_1 = nn.Linear(1, 32)
        self.linear_2 = nn.Linear(32, 32)
        self.output = nn.Linear(32, 1)
        self.dropout = otd.TransportedDropout(
            widths=(32, 32), flow_widths=(16, 16)
        )

    def forward(self, x, *, generator=None):
        masks = self.dropout.sample(generator)
        x = masks.apply(torch.nn.functional.gelu(self.linear_1(x)), layer=0)
        x = masks.apply(torch.nn.functional.gelu(self.linear_2(x)), layer=1)
        return self.output(x)


model = MyNetwork()
x = torch.linspace(-1, 1, 64).reshape(-1, 1)
generator = torch.Generator().manual_seed(1)
predictions = torch.stack([model(x, generator=generator) for _ in range(16)])
loss, metrics = otd.objective(
    predictions,
    targets,
    dropout=model.dropout,
    generator=generator,
    lambda_kin=1e-6,
    num_kinetic_samples=2,
)
loss.backward()
```

Imports always name the backend explicitly. The package root deliberately
exports no model or loss symbols and imports neither framework.

The `widths` argument specifies the number of activation features masked at
each `masks.apply` call, in `layer` order. In this example, `widths=(32, 32)`
because both hidden-layer outputs contain 32 features. The feature dimension
must be the last tensor dimension. The required `flow_widths` argument defines
the hidden-layer widths of the velocity-field MLP; `(16, 16)` gives it two
hidden layers of 16 units each. By default the transported latent dimension is
`sum(widths)`. Passing, for example, `latent_dim=16` transports a 16-dimensional
state and learns a linear lifting from its final logits to the neuron-mask
logits.

## Bimodal experiment

The only bundled experiment is a two-branch cubic regression problem:

```bash
python examples/bimodal.py
```

The default experiment uses the following configuration:

- 20,000 epochs with AdamW, a learning rate of `1e-3`, and weight decay
  `1e-6`;
- random seed `1` and progress output every 100 epochs;
- two 32-unit hidden layers;
- `TransportedDropout` with widths `(32, 32)`, flow widths `(16, 16)`, dropout
  probability `0.5`, temperature `1.0`, four Euler integration steps, and GELU
  activations;
- 16 predictive samples per training and validation step;
- kinetic regularization weight `1e-6`, estimated from two samples;
- 32 training points per branch and 128 validation points per branch;
- 128 final predictive samples evaluated on 300 points in `[-1.1, 1.1]`.

The configurable command-line defaults are equivalent to:

```bash
python examples/bimodal.py \
  --epochs 20000 \
  --learning-rate 1e-3 \
  --seed 1 \
  --print-every 100 \
  --output-dir outputs/bimodal
```

For a quick end-to-end check:

```bash
python examples/bimodal.py --epochs 10 --output-dir /tmp/otd-bimodal
```

The script writes its configuration, final metrics, complete training history,
and sampled predictions to the selected output directory. Add `--plot` to also
generate the predictive-sample plot and a log-log plot of the training and
validation Energy Scores (this requires Matplotlib):

```bash
python examples/bimodal.py --plot
```

## Citation

If you use OTD in your research, please cite the paper.

```bibtex
@inproceedings{lorenzon2027optimal,
  title     = {Optimal Transport Dropout for Structured Predictive Uncertainty},
  author    = {Lorenzon, Giacomo and Regazzoni, Francesco},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=ihJ6kbn2DV}
}
```

## License

The code is released under the [BSD 3-Clause License](LICENSE).

The [paper](https://openreview.net/forum?id=ihJ6kbn2DV) by Giacomo Lorenzon and
Francesco Regazzoni is licensed under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
