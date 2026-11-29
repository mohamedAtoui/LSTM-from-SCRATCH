"""Fit a one-step oscillating signal forecast; no training runs on import."""

import argparse
import json
from pathlib import Path

import numpy as np
from LSTMcell import LSTM, Layer_Dense


def run(epochs=150, hidden=12, lr=0.01, clip=1.0, normalize=True, seed=42):
    if epochs < 1 or lr <= 0 or clip < 0:
        raise ValueError("epochs/lr must be positive; clip must be nonnegative")
    time = np.linspace(0, 8 * np.pi, 400)
    signal = np.sin(time) + 0.3 * np.sin(3 * time) + 0.04 * time
    split = int(0.8 * (len(signal) - 1))
    mean = float(signal[:split].mean()) if normalize else 0.0
    std = float(signal[:split].std()) if normalize else 1.0
    values = (signal - mean) / std
    inputs, target = values[:-1, None], values[1:, None]
    model, head = LSTM(hidden, seed=seed), Layer_Dense(hidden, 1, seed=seed)
    params = {**model.parameters(), "head_w": head.weights, "head_b": head.biases}
    first = {k: np.zeros_like(v) for k, v in params.items()}
    second = {k: np.zeros_like(v) for k, v in params.items()}
    history = []
    for step in range(1, epochs + 1):
        prediction = head.forward(model.forward(inputs[:split]))
        residual = prediction - target[:split]
        history.append(float(np.mean(residual**2)))
        model.backward(head.backward(2 * residual / split))
        grads = {**model.grads, "head_w": head.dweights, "head_b": head.dbiases}
        norm = np.sqrt(sum(np.sum(g**2) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-12)) if clip else 1.0
        for name, value in params.items():
            gradient = grads[name] * scale
            first[name] = 0.9 * first[name] + 0.1 * gradient
            second[name] = 0.999 * second[name] + 0.001 * gradient**2
            value -= (
                lr
                * (first[name] / (1 - 0.9**step))
                / (np.sqrt(second[name] / (1 - 0.999**step)) + 1e-8)
            )
    prediction = head.forward(model.forward(inputs)) * std + mean
    rmse = float(np.sqrt(np.mean((prediction[split:, 0] - signal[split + 1 :]) ** 2)))
    naive = float(np.sqrt(np.mean((signal[split:-1] - signal[split + 1 :]) ** 2)))
    return {
        "config": {
            "epochs": epochs,
            "hidden": hidden,
            "lr": lr,
            "clip": clip,
            "normalize": normalize,
            "seed": seed,
        },
        "normalization": {"mean": mean, "std": std, "fit_samples": split},
        "train_mse": history,
        "test_rmse_signal_units": rmse,
        "previous_value_rmse_signal_units": naive,
        "test_samples": len(target) - split,
        "evaluation": "chronological one-step forecast; actual past observations are available",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--hidden", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument(
        "--clip",
        type=float,
        default=1.0,
        help="Global gradient norm; 0 disables clipping",
    )
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/training.json"))
    args = parser.parse_args()
    result = run(
        args.epochs, args.hidden, args.lr, args.clip, not args.no_normalize, args.seed
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "train_mse"}, indent=2))


if __name__ == "__main__":
    main()
