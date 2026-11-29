# Following the gradient

For timestep `t`, the input and previous hidden state produce four gates:

```
f = sigmoid(Uf x + Wf h + bf)     i = sigmoid(Ui x + Wi h + bi)
o = sigmoid(Uo x + Wo h + bo)     g = tanh(Ug x + Wg h + bg)
c_next = f * c + i * g           h_next = o * tanh(c_next)
```

`H[0]` and `C[0]` are zero initial states. Input `X[t]` creates `H[t+1]` and
`C[t+1]`. Therefore the forget-gate gradient uses `C[t]`, and recurrent weight
gradients use `H[t]`. Carry both `dh_next` and `dc_next` backward. Dropping either
loses a path through time. Matrix-vector derivatives use the transpose of `W`.

The test perturbs each parameter by ±1e-6 and compares the centered difference
with the analytic gradient. A second check maps the parameters to PyTorch's
`i,f,g,o` packed order and compares an entire sequence, including input gradients.
See the [PyTorch equations](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html).

Try changing one thing at a time:

1. Disable clipping with `--clip 0`; inspect loss rather than assuming it helps.
2. Change `--lr` while holding seed, epochs and hidden width fixed.
3. Compare the model with the previous-value RMSE recorded in the report.
4. Replace the signal only after checking gradients on the tiny model.

The saved comparison changes the final learning rate as well as using scaling
and clipping. It supports that configuration on this toy task, not a causal claim
that preprocessing alone improved learning.
