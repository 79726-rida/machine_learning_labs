# Lab 5: Frameworks and automatic differentiation

## 1. Goal

Implement a scalar automatic-differentiation engine with graph construction
and topological backpropagation, validate it against PyTorch autograd and
numerical gradients, train a tiny model on `make_moons` with it and compare
speed with PyTorch, then on the PyTorch side inspect a model's computation
graph, compare eager vs. compiled/traced execution after warm-up, and
measure the cost of a non-contiguous tensor view.

## 2. Method

- Environment: same Python 3.12 venv as Lab_1/Lab_3/Lab_4 (`requirements.txt`,
  `torch==2.3.1`). CPU only (no CUDA/MPS).
- **Engine (`src/engine.py`, tasks 1-3).** A `Value` node stores `data`,
  `grad`, a set of parent nodes (`_prev`), and a `_backward` closure that
  encodes the local derivative rule for whichever op created it. `+`, `*`,
  `**` (int/float exponent only), `relu()`, `sigmoid()` (clamped to
  `[1e-12, 1-1e-12]` so `log()` never sees exactly 0 or 1), and `log()` are
  implemented; `-`, unary negation, and `/` are derived from `+`/`*`/`**-1`.
  Every op records its output as a new `Value` with the inputs as parents.
  `backward()` does a DFS post-order traversal from the output (giving
  reverse topological order), zeroes every reachable node's `.grad`, sets
  the output's own `.grad = 1.0`, then calls each node's `_backward()` in
  reverse order — since every `_backward` does `+=` rather than `=`, a node
  used by more than one downstream op correctly accumulates contributions
  from each of them instead of the later one overwriting the earlier.
- **Gradient check (`src/check_gradients.py`, task 4).** 8 scalar
  `(a, b, c)` triples (`random.seed(42)`), loss
  `L = sum(((a_i*b_i + c_i)**2).relu())`. Compared three ways: engine
  `backward()`, PyTorch (`float64` tensors, `requires_grad=True`,
  `.backward()`), and central-difference numerical gradients
  (`eps=1e-5`) computed by directly re-evaluating the plain-Python forward
  function at `x±eps` per scalar.
- **`make_moons` model (`src/mlp.py`, `src/moons_train.py`, task 5).**
  `sklearn.datasets.make_moons(n_samples=200, noise=0.2, random_state=42)`,
  features standardized. Architecture 2 → 8 → 1, sigmoid after both layers,
  BCE loss, exactly as specified. To make the speed comparison apples-to-
  apples, both implementations start from **identical weights**: a NumPy
  RNG (seed 0) draws the initial `Linear` weights once, which are then fed
  into both the scratch `MLP` (built from `engine.Value`) and an equivalent
  `torch.nn.Sequential`-style model. Training is full-batch gradient descent
  (no momentum/Adam, so both optimizers are mathematically identical),
  60 epochs, `lr=0.5`. Each implementation is trained 5 times from the same
  starting point (deterministic; the 5 repeats measure wall-clock noise, not
  stochastic variation) and the **median** wall-clock training time is
  reported, per the manual.
- **Compiled vs. eager + contiguity (`src/compile_compare.py`, task 6).** A
  separate, slightly larger `SmallNet` (`Linear(64,128)→ReLU→Linear(128,64)
  →ReLU→Linear(64,10)`) is used for this task (independent of the moons
  model). The computation graph is inspected two ways: (a) walking
  `out.grad_fn.next_functions` recursively from a scalar output, and (b)
  `torch.fx.symbolic_trace`, dumping both to `results/`. Eager vs.
  compiled/traced timing: 10 warm-up iterations, then the median of 50
  forward passes at batch size 256, `torch.no_grad()`. The manual allows
  falling back to tracing/scripting if compilation isn't supported in this
  environment — `torch.compile` was attempted first, with
  `torch.jit.trace` as the documented fallback. Contiguity cost: a
  2048×2048 tensor vs. its `.t()` view (same shape, transposed strides,
  `is_contiguous() == False`), median of 30 runs of `.sum(dim=1)` on each,
  after a 5-iteration warm-up.

## 3. Results

**Task 4 — gradient check** (`results/gradient_check.txt`)

| comparison | max abs grad diff | threshold | pass |
|---|---|---|---|
| engine vs. PyTorch autograd | 0.00e+00 | 1e-6 | yes |
| engine vs. numerical (central diff.) | 1.96e-10 | 1e-6 | yes |

Loss itself also matches exactly: engine `29.3980236160` vs. PyTorch
`29.3980236160` (abs diff `0.00e+00`).

**Task 5 — `make_moons`, engine vs. PyTorch** (`results/moons_training_summary.txt`,
`results/moons_timing.csv`, `results/moons_loss_curve.png`)

| | final train loss | final train accuracy | median training time (60 epochs, 5 runs) |
|---|---|---|---|
| scratch engine | 0.364264 | 0.8500 | 4.3289 s |
| PyTorch | 0.364264 | 0.8500 | 0.0056 s |

PyTorch is **~776× faster** than the scalar engine for identical training
(same weights, same update rule, same 60 epochs — loss and accuracy match
to 6 decimal places, confirming both implementations compute the same
thing).

![make_moons training loss: scratch engine vs PyTorch](results/moons_loss_curve.png)

**Task 6 — eager vs. compiled/traced, and contiguity**
(`results/compile_and_contiguity.txt`, `results/torch_autograd_graph.txt`,
`results/torch_fx_graph.txt`)

- `torch.compile(model)` raised `RuntimeError: Dynamo is not supported on
  Python 3.12+` in this environment (`torch==2.3.1`'s Dynamo frontend caps
  out at Python 3.11), so, per the manual's explicit fallback instruction,
  `torch.jit.trace` was used instead for the "compiled" path.
- `SmallNet` forward, batch 256, median of 50 runs after 10 warm-up
  iterations:

  | path | median time |
  |---|---|
  | eager | 4.12e-05 s |
  | `torch.jit.trace` | 4.03e-05 s |

  Speedup: **1.02×** — essentially no difference.
- Contiguity, 2048×2048 tensor, `.sum(dim=1)`, median of 30 runs:

  | tensor | `is_contiguous()` | stride | median time |
  |---|---|---|---|
  | `base` | `True` | `(2048, 1)` | 1.798e-04 s |
  | `base.t()` | `False` | `(1, 2048)` | 5.301e-04 s |

  The non-contiguous view is **~2.95× slower** to reduce over `dim=1`.

## 4. Conclusions

1. **The engine is correct, not approximately correct.** It matches
   PyTorch's autograd exactly (`0.00e+00` max diff over 24 gradient
   components across 3 inputs × 8 examples) and the numerical gradient to
   `~2e-10`, two orders of magnitude tighter than the required `1e-6`. This
   validates both the per-op local derivative rules (`+`, `*`, `**2`,
   `relu`) and, more importantly, the gradient-*accumulation* design: `a`
   and `b` each feed into the shared `a*b` node, and the sum-over-8-examples
   loss means every leaf is reused many times — had `_backward` used `=`
   instead of `+=`, only the last-visited usage of each node would survive
   and the check would fail, not merely be imprecise.
2. **Framework overhead, not FLOPs, explains the 776× gap on `make_moons`.**
   The two implementations run the mathematically identical algorithm
   (same weights, same full-batch gradient descent, same 60 epochs) and
   converge to the same loss and accuracy, so the gap is pure constant-
   factor engineering cost: the scalar engine allocates a Python object
   (with its own dict, closure, and parent set) for *every individual
   scalar multiply-add*, while PyTorch's `nn.Linear` does the same 2→8 and
   8→1 affine maps as two BLAS matmuls over the whole 200-example batch at
   once. This is the Ch. 7 framework-overhead story made concrete: at this
   problem size the real cost is op-dispatch and object creation, not
   arithmetic.
3. **Compilation/tracing gave essentially no speedup here (1.02×), and that
   is itself the expected result, not a failure.** `SmallNet` is three
   small `Linear` layers and two `ReLU`s on a modest batch — there is
   little redundant Python-side dispatch overhead for tracing to remove and
   no elaborate operator-fusion opportunity for a compiler to exploit at
   this scale on CPU; the per-call cost is already dominated by the BLAS
   matmuls themselves, which both eager and traced execution call
   identically. Compilation/tracing pays off when the *uncompiled* overhead
   is large relative to the compute it wraps — many small ops, Python-level
   control flow, or repeated execution of the same graph shape at scale —
   none of which applies to one forward pass of a 3-layer MLP. This also
   explains why `torch.compile` itself wasn't exercisable at all here:
   Dynamo (its Python-bytecode-tracing frontend) doesn't yet support
   Python 3.12, so the environment's own constraint, not the model, forced
   the tracing fallback the manual anticipates.
4. **Non-contiguous memory layout has a real, measurable cost (~3×) even
   for a trivial reduction.** `base.t()` is still logically a 2048×2048
   matrix, just viewed with swapped strides (`(1, 2048)` vs. `(2048, 1)`);
   summing over `dim=1` on the transposed view means each of the 2048
   "rows" being summed is actually 2048 elements spread `2048 * 4` bytes
   apart in memory, defeating cache-line reuse, versus the contiguous case
   where a row is 2048 contiguous floats. This is exactly the Ch. 7 tensor-
   representation point: a view can be "free" to create (no data copy) but
   not free to *use* — the access pattern it implies still has to pay for
   itself at compute time.
