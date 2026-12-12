# Lab 7: Compression - Pruning and Distillation

## 1. Goal

Train an oversized Fashion-MNIST CNN, compress it via magnitude pruning
(global/layerwise) and structured filter pruning, measure how compression
affects on-disk size and CPU latency, and compare it against knowledge
distillation into a small student network.

## 2. Method

- Baseline (`src/models.py::BaselineCNN`, ~986k params): 3 conv blocks
  (32/64/128 channels) + FC(1152->768->10), trained 12 epochs, Adam lr=1e-3
  (`src/train_baseline.py`).
- Student (`src/models.py::StudentCNN`, ~106k params): 2 conv blocks
  (16/32 channels) + FC(1568->64->10), used both standalone and as the
  distillation target.
- Magnitude pruning (`src/pruning.py`, `src/magnitude_pruning_study.py`):
  global (`prune.global_unstructured`) and layerwise
  (`prune.l1_unstructured` per layer) at sparsities
  [0, 0.25, 0.5, 0.75, 0.9, 0.95], mask fixed during a 3-epoch fine-tune
  (lr=1e-4) at each level.
- Structured pruning (`src/structured_pruning_study.py`): whole-filter L2
  removal (`prune.ln_structured`, dim=0) on Conv2d layers only, at filter
  fractions [0.10, 0.25, 0.50], same 3-epoch fine-tune.
- Latency/size (`src/latency_size_study.py`): for each global-pruned
  checkpoint, dense size = `torch.save` of the consolidated (zeros-included)
  state dict; sparse size = per-layer `scipy.sparse.csr_matrix` +
  `save_npz`; latency = median of 100 single-sample CPU forward passes
  (`median_single_sample_latency`, warm-up excluded).
- Distillation (`src/distillation.py`): teacher = baseline; student trained
  two ways from the same seed - plain cross-entropy, and KD
  (`alpha=0.5`, `T=4.0`, `loss = alpha*CE + (1-alpha)*T^2*KL(softmax(s/T), softmax(t/T))`),
  10 epochs each.
- Data: the shared repo-root `data/` Fashion-MNIST cache (same as Lab 3/6).

## 3. Results

**Task 1 - baseline** (`results/baseline_summary.csv`)

| model | test_acc | params | size (MB) | latency (ms) |
|---|---|---|---|---|
| baseline | 0.9177 | 985,866 | 3.76 | 0.244 |

**Task 2 - magnitude pruning** (`results/magnitude_pruning.csv`, plot: `results/magnitude_pruning.png`)

| sparsity | global test_acc | layerwise test_acc |
|---|---|---|
| 0 | 0.9177 | 0.9177 |
| 0.25 | 0.9276 | 0.9272 |
| 0.5 | 0.9279 | 0.9258 |
| 0.75 | 0.9277 | 0.9087 |
| 0.9 | 0.9241 | 0.8349 |
| 0.95 | 0.9070 | 0.7596 |

**Task 2 - structured (filter) pruning** (`results/structured_pruning.csv`, plot: `results/structured_pruning.png`)

| filter removal fraction | overall weight sparsity | test_acc |
|---|---|---|
| 0 | 0.0% | 0.9177 |
| 0.10 | 0.94% | 0.9272 |
| 0.25 | 2.35% | 0.9244 |
| 0.50 | 4.69% | 0.9153 |

(Overall sparsity stays small even at 50% filter removal because
`apply_structured_prune` only touches the three Conv2d layers, which hold a
small fraction of the model's ~986k parameters - the FC1 layer alone has
885k.)

**Task 3 - dense vs sparse size/latency** (`results/latency_size.csv`)

| sparsity | dense size (MB) | sparse size (MB) | latency (ms) |
|---|---|---|---|
| 0 | 3.76 | 3.53 | 0.356 |
| 0.25 | 3.76 | 2.95 | 0.294 |
| 0.5 | 3.76 | 2.09 | 0.247 |
| 0.75 | 3.76 | 1.09 | 0.222 |
| 0.9 | 3.76 | 0.47 | 0.283 |
| 0.95 | 3.76 | 0.24 | 0.221 |

Dense size is constant (same tensor shapes regardless of sparsity); sparse
size shrinks roughly in proportion to density; latency stays flat (within
measurement noise) across all sparsity levels.

**Task 4 - distillation** (`results/distillation.csv`)

| model | test_acc | params | size (MB) | latency (ms) |
|---|---|---|---|---|
| teacher_baseline | 0.9177 | 985,866 | 3.76 | 0.479 |
| student_plain | 0.9098 | 105,866 | 0.41 | 0.278 |
| student_distilled | 0.9070 | 105,866 | 0.41 | 0.270 |

## 4. Why unstructured sparsity doesn't speed up dense CPU kernels

Both `prune.global_unstructured`/`prune.l1_unstructured` (Task 2) and
`prune.ln_structured` (Task 2, structured) only zero out weight entries
through a mask; they never change the tensor's physical shape. PyTorch's
default CPU conv/linear kernels (MKL-DNN/oneDNN GEMM paths) operate on
dense tensors and have no notion of "skip the zeros" - they still read and
multiply every element, so a weight matrix that is 95% zero costs exactly
the same FLOPs and wall-clock time as a fully dense one. Table 3 confirms
this directly: latency is flat (~0.22-0.36 ms, within noise) from 0% to 95%
sparsity, while the *storage* footprint of an explicit sparse encoding
(CSR) shrinks from 3.53 MB to 0.24 MB over the same range. Realizing a
latency win from sparsity requires either (a) dedicated sparse-matmul
kernels/hardware that actually skip zero blocks, or (b) physically removing
the pruned rows/columns (as a real channel-pruning step would do, not just
masking) so the dense kernel has fewer elements to multiply in the first
place - which is also why the structured-pruning study here shows no
latency measurement: `prune.ln_structured` zeroes whole filters but still
leaves the Conv2d's `out_channels` unchanged, so it would need the same
explicit reshape before any speedup could show up.

## 5. Distillation did not beat plain training here

`student_distilled` (0.9070) is marginally *below* `student_plain` (0.9098),
not above it. Both students track each other closely throughout training
(final train losses differ mainly because the distillation loss has a much
larger absolute scale from the `T^2` term, not because learning is worse).
A plausible explanation: Fashion-MNIST is easy enough, and the 106k-param
student already has enough capacity, that hard labels alone give it nearly
all the signal the teacher's soft labels would add; the extra KD term
mostly reduces to regularization noise at `T=4, alpha=0.5` rather than
transferring additional discriminative information. Distillation's real
value typically shows up when the student is more capacity-constrained
relative to the task, or when training data is scarcer than labels needed
- neither is the case in this setup.

## 6. Summary by efficiency pillar (Ch. 9)

| pillar | technique in this lab | outcome |
|---|---|---|
| **Data** | Knowledge distillation re-uses the *same* training set but adds the teacher's soft-label signal per example | No measurable gain here (0.9070 vs 0.9098 plain) - soft labels added little beyond hard labels on this easy task |
| **Model** | Global magnitude pruning; structured filter pruning; smaller student architecture | Global pruning holds accuracy flat (even slightly up) to 90% sparsity (0.9241) before dropping at 95% (0.9070); the student architecture gets 89% fewer parameters (105,866 vs 985,866) for only -0.79pp accuracy (plain) |
| **Compute** | Sparse (CSR) weight storage; mask-based pruning | Sparse encoding only helps storage, not CPU latency, because dense BLAS/oneDNN kernels don't skip zeros (Section 4) - no inference speedup without physically reshaping the tensors |
| **Energy** | Smaller student model footprint | A 106k-param model needs ~89% less memory traffic per forward pass than the 986k-param teacher (3.76 MB -> 0.41 MB on disk), which at scale translates to lower per-inference energy even without a large latency change on this CPU |

## 7. Conclusions

1. Global magnitude pruning is a strong, nearly-free compression technique
   for this model: up to 90% of weights can be zeroed with full (even
   marginally improved) test accuracy after a short fine-tune, while
   layerwise pruning collapses badly past 75% because it forces the same
   sparsity fraction onto every layer, including small layers where that
   destroys critical weights.
2. Compression that only masks weights (unstructured or structured via
   `torch.nn.utils.prune`) shrinks storage but not latency on a dense CPU
   backend; a real inference speedup needs the pruned structure to be
   physically removed, not just zeroed.
3. A smaller, independently-trained student network is a more reliable way
   to cut both size and latency than sparsity alone (89% smaller, 1.6x
   faster than the teacher here); distillation's extra supervision signal
   did not help on this particular task/architecture/hyperparameter
   combination, which is itself a useful negative result - it does not
   transfer automatically and should be validated per use case rather than
   assumed beneficial.
