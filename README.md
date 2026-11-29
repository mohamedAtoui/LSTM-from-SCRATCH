# LSTM from scratch

A NumPy implementation of an LSTM and its gradients, followed by a small
one-step forecasting lesson. The equations are visible; no autodiff is used.

## Run

Use Python 3.11 or 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
python train.py
python -m pytest -q
```

Training writes its configuration, loss history, normalization statistics and
chronological test RMSE to `outputs/training.json`. Nothing runs on import.
Install PyTorch to also run the reference gradient comparison.

## What the example shows

The target is a sine wave with a harmonic and a small trend. Inputs are previous
observations; the final 20% is held out. Normalization uses training values only.
The forecast is one step ahead, rather than an autonomous rollout.

A fixed 150-epoch CPU run with 12 hidden units and seed 42 produced:

| Normalization | Gradient norm cap | Learning rate | Test RMSE |
|---|---:|---:|---:|
| None | None | 0.001 | 0.1680 |
| Training statistics | None | 0.001 | 0.2519 |
| Training statistics | 1 | 0.001 | 0.2519 |
| Training statistics | 1 | 0.01 | 0.0347 |

[All configurations and learning curves](examples/optimization.json) are saved.
Normalization and clipping alone did not improve this run. The learning-rate
change helped; one signal and seed do not establish a general optimum.

## Read the code

- [`LSTMcell.py`](LSTMcell.py): gates, state updates and backward pass.
- [`train.py`](train.py): train-only scaling, Adam and gradient clipping.
- [`tests/test_gradients.py`](tests/test_gradients.py): every parameter and input
  checked against finite differences; outputs and gradients checked against PyTorch.
- [`docs/lesson.md`](docs/lesson.md): state indexing and exercises.

`Dataset.py` keeps the original training command working. The older loss image
in `assets/` predates the corrected backward pass.
