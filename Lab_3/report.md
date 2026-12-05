# Lab 3: Architectures and their costs

## 1. Goal

Implement comparable MLP, CNN, and attention architectures for Fashion-MNIST,
hand-calculate their FLOPs and compare against profiling tools, measure
inference latency, train all three, and judge which architecture is most
cost-effective using accuracy, parameter count, latency, and the Ch. 4.6-4.7
access-pattern concepts.

## 2. Method

- Environment: same Python 3.12 venv as Lab_1 (`requirements.txt`). Deviation:
  `thop==0.1.1.post2209072238` imports `distutils`, which Python 3.12 removed
  from the standard library; `setuptools` (which ships a compatibility shim)
  had to be installed in the venv to make `import thop` work.
- Device: CPU (no CUDA/MPS used), so all latency numbers below are CPU
  numbers.
- Data: `torchvision.datasets.FashionMNIST`, `ToTensor()` +
  `Normalize((0.2860,), (0.3530,))`. Official 60k train split into 55k
  train / 5k val via `random_split` (seed 42); official 10k test held out.
  Batch size 128 everywhere. (`src/data.py`)
- Models (`src/models.py`), built exactly to the manual's per-layer spec:
  - **MLP**: Flatten → Linear(784,256) → ReLU → Linear(256,128) → ReLU →
    Linear(128,10).
  - **CNN**: Conv2d(1,16,3,pad=1) → ReLU → MaxPool2 → Conv2d(16,32,3,pad=1) →
    ReLU → MaxPool2 → Flatten → Linear(1568,10).
  - **Attention**: 28×28 image split into 16 patches of 7×7, flattened to 49
    and linearly projected to `d_model=64`, plus a learnable positional
    embedding (needed since mean-pooled self-attention is otherwise
    permutation-invariant to patch order). Two `TransformerEncoderLayer`s
    (`d_model=64`, `nhead=4`, `dim_feedforward=128`), mean pool over patches,
    Linear(64,10).
  - Note on size: the manual asks to "target 100k-150k parameters" but then
    gives an exact per-layer spec for each model. Following that spec
    literally gives 235,146 (MLP), 20,490 (CNN), and 71,818 (Attention)
    parameters (`torchinfo.summary`, `results/torchinfo_summaries.txt`) —
    none in the 100k-150k band. The explicit architecture was kept as
    specified rather than resized to hit the target, since it is what the
    FLOP/latency comparisons below are keyed to.
- Cost (`src/flops.py`, `src/profile_cost.py`):
  - Hand FLOPs from the manual's formulas: Linear `2*in*out`, Conv2d
    `2*K*K*C_in*C_out*H_out*W_out`, and per attention encoder layer: QKV
    projections `2*seq*d_model*3*d_model`, attention scores
    `2*seq^2*d_model`, weighted sum `2*seq^2*d_model`, output projection
    `2*seq*d_model*d_model`, and the two-layer feed-forward
    `2*seq*d_model*dim_ff*2`.
  - Measured with `thop.profile` on a batch-1 dummy input (MACs × 2 → FLOPs).
  - Params with `torchinfo.summary`.
  - Latency: median of 100 runs at batch 1, median of 20 runs at batch 128,
    after a 10-iteration warm-up, on random noise input (`src/latency.py`).
- Training (`src/train.py`): `torch.manual_seed(42)`, Adam, lr 1e-3, 5 epochs,
  `CrossEntropyLoss`, batch 128; test accuracy measured once after the 5th
  epoch; each trained model's `state_dict` saved to
  `results/model_<name>.pt`.
- Plots (`src/plot_tradeoffs.py`): accuracy vs. parameters, accuracy vs.
  batch-1 latency.

## 3. Results

**Parameters, FLOPs, and latency** (`results/params_flops.csv`)

| model | params | hand FLOPs | thop FLOPs | gap | latency b=1 (µs) | latency b=128 (µs) |
|---|---|---|---|---|---|---|
| MLP | 235,146 | 469,504 | 469,504 | 0.0% | 26.2 | 106.7 |
| CNN | 20,490 | 2,063,488 | 2,063,488 | 0.0% | 156.6 | 5,687.8 |
| Attention | 71,818 | 2,329,856 | 101,632 | -95.6% | 189.7 | 5,585.9 |

**Single-layer hand FLOPs** (`results/single_layer_flops.csv`)

| layer | hand FLOPs |
|---|---|
| Linear (784→256, MLP fc1) | 401,408 |
| Conv2d (1→16, 3×3, 28×28, CNN conv1) | 225,792 |
| Attention encoder layer (seq=16, d_model=64, dim_ff=128) | 1,114,112 |

**Test accuracy after 5 epochs** (`results/test_accuracy.csv`)

| model | test accuracy |
|---|---|
| MLP | 0.8808 |
| CNN | 0.8958 |
| Attention | 0.8553 |

**Explaining the FLOP gap.** For MLP and CNN, hand-calculated and
`thop`-measured FLOPs match exactly (0.0% gap) — both only contain
`nn.Linear`/`nn.Conv2d` ops, which is exactly what the Ch. 4 formulas and
`thop`'s built-in hooks both cover, and no other op (ReLU, pooling) adds
FLOPs under either method. For Attention, `thop` reports 101,632, which is
precisely `patch_embed (16*2*49*64=100,352) + classifier (2*64*10=1,280)` —
i.e. it only sees the two plain `nn.Linear` layers outside the encoder.
`thop` does not have hooks for `nn.TransformerEncoderLayer` /
`nn.MultiheadAttention`, whose internals call fused/functional ops
(`F.linear`, `bmm`) that aren't matched to a traced module, so every QKV
projection, attention-score matmul, weighted sum, output projection, and
feed-forward inside both encoder layers is silently dropped. The hand
calculation (2.33M FLOPs) is the correct total; `thop`'s 101.6K
undercounts the real cost of the attention model by roughly 23×.

**Trade-off plots**

![Accuracy vs. parameters](results/accuracy_vs_params.png)

![Accuracy vs. latency](results/accuracy_vs_latency.png)

## 4. Conclusions

1. **CNN is the most cost-effective architecture here.** It gets the best
   test accuracy (89.6%) with the fewest parameters by far (20.5k — 3.5×
   fewer than Attention and 11.5× fewer than MLP). This is the Ch. 4.6
   weight-sharing story directly: a convolution reuses the same small
   (3×3) filter at every spatial position, so its parameter count is
   independent of image size, while the MLP pays for a separate weight per
   input pixel per output unit in its first layer.
2. **Raw FLOPs are a poor proxy for latency at this scale.** The CNN does
   more hand-calculated work than Attention would need if it were
   accounted for correctly (2.06M vs 2.33M), and over 4× the thop-visible
   FLOPs of Attention, yet both run at nearly identical batch-128 latency
   (~5.6 ms) and Attention is in fact slower at batch 1 (189.7 µs vs
   156.6 µs). Per Ch. 4.7, this is an access-pattern/overhead effect, not a
   compute-bound one: at seq_len=16 the attention layers are dominated by
   many small ops (two small matmuls per head, LayerNorm, residual adds)
   whose kernel-launch and memory-movement overhead doesn't amortize the
   way a single large, regular convolution or matmul does. Attention's
   theoretical efficiency advantages only show up at much larger sequence
   lengths than the 16 patches used here.
3. **MLP batches far more efficiently than CNN or Attention** (26.2 µs → 106.7
   µs going from batch 1 to 128, i.e. sub-linear scaling into ~0.83 µs/sample)
   because its FLOPs are concentrated in two large, regular dense matmuls
   that saturate CPU vector units well even at batch 1 and scale almost for
   free with batch size; CNN and Attention gain much less from batching
   (both scale roughly linearly, ~36× latency for 128× the samples) since
   their cost is spread over many smaller conv/attention kernels with lower
   arithmetic intensity per call.
4. **Attention is the worst trade-off at this problem size**: lowest
   accuracy, more real FLOPs than either baseline, and no latency advantage.
   It is not that attention is a bad mechanism in general — it is that 16
   patches and 2 encoder layers are too small a regime for self-attention's
   strengths (modeling long-range dependencies across many tokens) to pay
   for its fixed per-token overhead, so on Fashion-MNIST-sized inputs a
   convolution remains the better default.
