# Lab 2: Forward/Backward Pass From Scratch

## 1. Goal

Implement a 2-hidden-layer MLP (NumPy only, no autograd) end to end: data
loading, forward pass, cross-entropy loss, hand-derived backprop verified by
numerical gradient checking, an SGD training loop, a learning-rate/width
sweep, and forward/backward timing.

## 2. Method

- Environment: this lab predates the pinned `requirements.txt` stack, so it
  keeps its own local `.venv` (numpy 2.0.2, scikit-learn 1.6.1, matplotlib
  3.9.4 — see root `README.md`).
- Data (`src/data.py`): `sklearn.datasets.load_digits`, inputs scaled to
  `[0, 1]` by dividing by 16, labels one-hot encoded, stratified 70/30 split
  (`random_state=42`).
- Network (`src/network.py`): Input 64 → hidden `W` → ReLU → hidden `W` →
  ReLU → output 10 → softmax. Weights `N(0, 0.01)`, biases zero.
- Forward/loss (`src/forward.py`): manual matmuls + ReLU/softmax, mean
  cross-entropy loss.
- Backward (`src/backward.py`): hand-derived gradients via the chain rule,
  checked against central-difference numerical gradients on 10 randomly
  sampled weights (restricted to gradients with magnitude > 2e-5 and points
  that don't cross a ReLU kink, since both make a finite-difference check
  meaningless rather than indicate a bug).
- Training (`src/train.py`): plain SGD (no momentum), batch size 32.
- Sweep (`src/run_sweep.py`): all combinations of `lr ∈ {0.001, 0.01, 0.1}`
  and `hidden_width ∈ {16, 64}`, 50 epochs each.
- Timing (`src/timing.py`): median of 100 single-batch (32 samples) forward
  and backward calls at `hidden_width=64`.

## 3. Results

**Sanity checks**

- Forward pass output shape `(1257, 10)`, softmax rows sum to 1 within
  `4.4e-16`.
- Untrained loss `2.3026`, matching the expected `ln(10) = 2.3026` for a
  10-way softmax at initialization.
- Gradient check: **10/10** sampled weights passed (`results/gradient_check.txt`),
  relative error at most `7.6e-7` — well under the `1e-6` pass threshold.

**Timing** (`results/timing.txt`, batch size 32, `hidden_width=64`)

| pass | median time |
|---|---|
| forward | 0.0240 ms |
| backward | 0.0259 ms |
| backward / forward ratio | 1.08x |

**LR / width sweep, final test accuracy after 50 epochs** (`results/sweep_accuracy.csv`)

| hidden width | lr | final test acc |
|---|---|---|
| 16 | 0.001 | 0.1019 |
| 16 | 0.01 | 0.1019 |
| 16 | 0.1 | 0.4222 |
| 64 | 0.001 | 0.1019 |
| 64 | 0.01 | 0.1019 |
| **64** | **0.1** | **0.8963** |

![Training loss by learning rate and hidden width](results/loss_curves.png)

Best config (`W=64, lr=0.1`) trained params saved to `results/model_best.npz`
(`np.load` gives back `W1, b1, W2, b2, W3, b3`, plus `hidden_width`, `lr`,
`test_acc`).

## 4. Conclusions

1. Backprop is implemented correctly: the analytic gradient matches the
   numerical gradient to within `~1e-6` on every sampled weight, independent
   of the sweep results below.
2. **LR 0.001 and 0.01 never escape the initial plateau** (stuck at 10.2%
   test accuracy, i.e. chance level for 10 classes) at either width, and the
   loss curve plot shows both completely flat for all 50 epochs. With
   `N(0, 0.01)` weight init, pre-activations and hence gradients through two
   ReLU layers start tiny, and an LR of 0.001-0.01 isn't enough to move the
   weights out of that regime in 50 epochs — this is an optimization failure
   from (init scale × LR), not a capacity or architecture problem.
3. Only `lr=0.1` trains successfully, and width helps once the optimizer
   actually moves: `W=64` reaches 89.6% vs. `W=16`'s 42.2% at the same LR,
   consistent with the larger network needing fewer effective SGD steps per
   parameter to fit the same data.
4. Backward is barely more expensive than forward (1.08x) at this scale —
   expected, since with only two hidden layers of width ≤ 64 the extra
   backward matmuls (`A^T @ dZ`) are the same size as the forward ones, not
   a multiple of them the way deeper networks' reuse patterns would be.
