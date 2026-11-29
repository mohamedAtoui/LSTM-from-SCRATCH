import numpy as np
import pytest
from LSTMcell import LSTM, sigmoid


def test_finite_difference_every_gate_and_input():
    model = LSTM(2, input_size=2, seed=7)
    x = np.random.default_rng(8).normal(size=(4, 2))
    upstream = np.random.default_rng(9).normal(size=(4, 2))
    model.forward(x)
    dx = model.backward(upstream).copy()
    gradients = {k: v.copy() for k, v in model.grads.items()}
    epsilon = 1e-6
    for name, parameter in {**model.parameters(), "input": x}.items():
        expected = dx if name == "input" else gradients[name]
        for index in np.ndindex(parameter.shape):
            original = parameter[index]
            parameter[index] = original + epsilon
            plus = np.sum(model.forward(x) * upstream)
            parameter[index] = original - epsilon
            minus = np.sum(model.forward(x) * upstream)
            parameter[index] = original
            assert (plus - minus) / (2 * epsilon) == pytest.approx(
                expected[index], abs=2e-8
            )


def test_matches_pytorch_outputs_and_gradients():
    torch = pytest.importorskip("torch")
    model = LSTM(2, input_size=2, seed=13)
    cell = torch.nn.LSTM(2, 2).double()
    order = "ifgo"  # PyTorch's packed gate order.
    with torch.no_grad():
        cell.weight_ih_l0.copy_(
            torch.tensor(np.concatenate([getattr(model, "U" + g) for g in order]))
        )
        cell.weight_hh_l0.copy_(
            torch.tensor(np.concatenate([getattr(model, "W" + g) for g in order]))
        )
        cell.bias_ih_l0.copy_(
            torch.tensor(
                np.concatenate([getattr(model, "b" + g).ravel() for g in order])
            )
        )
        cell.bias_hh_l0.zero_()
    x = np.random.default_rng(14).normal(size=(5, 2))
    upstream = np.random.default_rng(15).normal(size=(5, 2))
    tx = torch.tensor(x[:, None, :], requires_grad=True)
    output, _ = cell(tx)
    np.testing.assert_allclose(
        model.forward(x), output.detach().numpy()[:, 0], atol=1e-12
    )
    (output[:, 0] * torch.tensor(upstream)).sum().backward()
    np.testing.assert_allclose(
        model.backward(upstream), tx.grad.numpy()[:, 0], atol=1e-12
    )
    for j, gate in enumerate(order):
        np.testing.assert_allclose(
            model.grads["U" + gate],
            cell.weight_ih_l0.grad.numpy()[2 * j : 2 * j + 2],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            model.grads["W" + gate],
            cell.weight_hh_l0.grad.numpy()[2 * j : 2 * j + 2],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            model.grads["b" + gate].ravel(),
            cell.bias_ih_l0.grad.numpy()[2 * j : 2 * j + 2],
            atol=1e-12,
        )


def test_sigmoid_extremes_are_finite():
    with np.errstate(over="raise"):
        np.testing.assert_allclose(
            sigmoid(np.array([-1000.0, 0.0, 1000.0])), [0, 0.5, 1]
        )
