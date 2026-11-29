"""A small NumPy LSTM with explicit backpropagation through time."""

import numpy as np


def sigmoid(x):
    """Evaluate the logistic function without overflowing exp."""
    return np.exp(-np.logaddexp(0, -x))


class LSTM:
    """One unbatched sequence, shaped (time, input_size), with zero initial state.

    U maps the input, W maps the previous hidden state, and b is a bias.
    f/i/o/g denote forget, input, output, and candidate gates respectively.
    """

    def __init__(self, n_neurons, input_size=1, seed=0):
        if min(n_neurons, input_size) < 1:
            raise ValueError("Hidden and input sizes must be positive")
        self.n_neurons = n_neurons
        self.input_size = input_size
        rng = np.random.default_rng(seed)
        for gate in "fiog":
            setattr(
                self,
                "U" + gate,
                rng.normal(
                    0, 1 / np.sqrt(input_size + n_neurons), (n_neurons, input_size)
                ),
            )
            setattr(
                self,
                "W" + gate,
                rng.normal(0, 1 / np.sqrt(n_neurons), (n_neurons, n_neurons)),
            )
            setattr(self, "b" + gate, np.zeros((n_neurons, 1)))

    def parameters(self):
        return {
            prefix + gate: getattr(self, prefix + gate)
            for gate in "fiog"
            for prefix in "UWb"
        }

    def forward(self, inputs):
        x = np.asarray(inputs, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if (
            x.ndim != 2
            or x.shape[1] != self.input_size
            or not len(x)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected a finite, nonempty (time, input_size) array")
        self.X_t = x
        self.H = [np.zeros((self.n_neurons, 1))]
        self.C = [np.zeros((self.n_neurons, 1))]
        self.gates = []
        for row in x:
            xt = row[:, None]
            h, c = self.H[-1], self.C[-1]
            gates = {}
            for gate in "fiog":
                z = (
                    getattr(self, "U" + gate) @ xt
                    + getattr(self, "W" + gate) @ h
                    + getattr(self, "b" + gate)
                )
                gates[gate] = np.tanh(z) if gate == "g" else sigmoid(z)
            c = gates["f"] * c + gates["i"] * gates["g"]
            h = gates["o"] * np.tanh(c)
            self.C.append(c)
            self.H.append(h)
            self.gates.append(gates)
        self.output = np.concatenate(self.H[1:], axis=1).T
        return self.output

    def backward(self, dvalues):
        upstream = np.asarray(dvalues, dtype=float)
        if upstream.shape != self.output.shape:
            raise ValueError("Hidden-state gradients must match forward output")
        self.grads = {
            name: np.zeros_like(value) for name, value in self.parameters().items()
        }
        self.dinputs = np.zeros_like(self.X_t)
        dh_next = np.zeros((self.n_neurons, 1))
        dc_next = np.zeros_like(dh_next)
        for t in reversed(range(len(self.X_t))):
            gate = self.gates[t]
            dh = upstream[t, :, None] + dh_next
            tanh_c = np.tanh(self.C[t + 1])
            dc = dc_next + dh * gate["o"] * (1 - tanh_c**2)
            derivatives = {
                "f": dc * self.C[t],
                "i": dc * gate["g"],
                "o": dh * tanh_c,
                "g": dc * gate["i"],
            }
            dh_next = np.zeros_like(dh)
            for name, derivative in derivatives.items():
                activation = gate[name]
                dz = derivative * (
                    (1 - activation**2)
                    if name == "g"
                    else activation * (1 - activation)
                )
                self.grads["U" + name] += dz @ self.X_t[t, None, :]
                self.grads["W" + name] += dz @ self.H[t].T
                self.grads["b" + name] += dz
                dh_next += getattr(self, "W" + name).T @ dz
                self.dinputs[t] += (getattr(self, "U" + name).T @ dz).ravel()
            dc_next = dc * gate["f"]
        for name, gradient in self.grads.items():
            setattr(self, "d" + name, gradient)
        return self.dinputs


class Layer_Dense:
    """An affine layer retained for the original notebook interface."""

    def __init__(self, n_inputs, n_neurons, seed=0):
        self.weights = np.random.default_rng(seed).normal(0, 0.1, (n_inputs, n_neurons))
        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs @ self.weights + self.biases
        return self.output

    def backward(self, dvalues):
        self.dweights = self.inputs.T @ dvalues
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        self.dinputs = dvalues @ self.weights.T
        return self.dinputs
