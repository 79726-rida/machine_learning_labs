# Lab 8: Quantization and Export

## 1. Goal

Quantize the Lab 7 baseline CNN manually at several bit widths, apply
post-training dynamic and static quantization, export to ONNX and verify
numerical agreement, and combine quantization with pruning/distillation to
pick a deployment variant per target (Cloud/Edge/Mobile/TinyML).

## 2. Method

- Model: the Lab 7 `BaselineCNN` (~986k params, test_acc=0.9177), reusing
  its checkpoint, data loader, and train/evaluate helpers (`src/data.py`,
  `src/models.py`, `src/common.py`, copied unchanged from Lab 7).
- Manual quantization (`src/manual_quant.py`): symmetric quantization
  (`scale = max(abs(W)) / (2^(bits-1) - 1)`, zero-point 0) of
  `classifier.1.weight` (the largest weight matrix, 1152x768) at 8/4/2-bit,
  per-tensor vs per-channel (per-output-row) scaling; error measured as MSE
  between the original and dequantized weights.
- Dynamic quantization (`src/dynamic_quant.py`):
  `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)`,
  backend = `qnnpack` (this machine is Apple Silicon/arm64; `fbgemm` is the
  Intel/AMD equivalent).
- Static quantization (`src/static_quant.py`): a `QuantizableBaselineCNN`
  wrapper (`QuantStub`/`DeQuantStub`, Conv+ReLU and Linear+ReLU fused),
  `qconfig = get_default_qconfig("qnnpack")`, calibrated on 500 random
  training images, then `convert`.
- ONNX export (`src/onnx_export.py`): `torch.onnx.export` of the float32
  baseline, output compared against ONNX Runtime (`CPUExecutionProvider`)
  on the same batch, latency = median of 100 single-sample runs.
- Variant comparison (`src/variant_comparison.py`): baseline, pruned
  (Lab 7's best global-magnitude checkpoint, 75% sparsity), distilled
  (Lab 7's distilled student), dynamic quant, static quant, and
  pruned+quant / distilled+quant (dynamic quantization applied to the
  pruned/distilled checkpoints - dynamic quant was used for both combo rows
  since it applies uniformly to any architecture without a separate
  per-model calibration/fusion graph, unlike static quantization).
- All latency numbers are single-sample CPU inference, median of 100 runs
  after a warm-up pass (consistent with Lab 7's methodology).

## 3. Results

**Task 1 - manual quantization error** (`results/manual_quant_error.csv`, layer `classifier.1.weight`)

| bits | per-tensor MSE | per-channel MSE |
|---|---|---|
| 8 | 8.84e-7 | 2.05e-7 |
| 4 | 2.91e-4 | 6.77e-5 |
| 2 | 2.38e-3 | 1.90e-3 |

**Task 2 - dynamic quantization** (`results/dynamic_quant.csv`)

| backend | test_acc | size (MB) | latency (ms) |
|---|---|---|---|
| qnnpack | 0.9181 | 1.21 | 0.43 |

**Task 3 - static quantization** (`results/static_quant.csv`, 500-image calibration)

| backend | test_acc | size (MB) | latency (ms) |
|---|---|---|---|
| qnnpack | 0.9189 | 0.95 | 0.41 |

**Task 4 - ONNX export/validation** (`results/onnx_validation.csv`)

| max abs diff vs PyTorch | tolerance | matches | ONNX Runtime latency (ms) |
|---|---|---|---|
| 7.06e-5 | 1e-4 | True | 0.21 |

**Task 5 - variant comparison** (`results/variant_comparison.csv`, plot: `results/variant_comparison.png`)

| variant | test_acc | size (MB) | latency (ms) |
|---|---|---|---|
| baseline | 0.9177 | 3.76 | 0.23 |
| pruned | 0.9277 | 3.76 | 0.22 |
| distilled | 0.9070 | 0.41 | 0.10 |
| dynamic_quant | 0.9181 | 1.21 | 0.38 |
| static_quant | 0.9189 | 0.95 | 0.41 |
| pruned+quant | 0.9278 | 1.21 | 0.38 |
| distilled+quant | 0.9065 | 0.12 | 0.27 |

(`pruned` keeps the dense, zeros-included size - Lab 7 already showed an
explicit sparse encoding would bring it down to ~1.09 MB on disk without
changing inference latency, since dense CPU kernels don't skip zeros.)

**Task 6 - individual project milestone**: `project/` (ingestion,
validation, data pipeline, baseline CNN, `results/metrics.json`) - see
`project/data_card.md`. Baseline test_acc=0.8948 (matching the figure
already recorded in the Lab 6 proposal), 20,490 params, 82.8 KB, 0.10 ms.

## 4. Why calibration must use representative data (Task 3)

Static quantization picks one scale/zero-point per activation tensor from
the value ranges it *observes* during calibration, then freezes them for
all future inputs. If the calibration subset doesn't represent the real
input distribution - e.g. too few images, images from only some classes,
or synthetic/out-of-distribution inputs - the observed min/max will not
match what the model sees at test time: either the chosen range clips real
activations that exceed it (destroying information) or leaves unused
headroom at both ends (wasting int8's already-limited 256 levels). Both
degrade accuracy below what the same quantization scheme would achieve with
a calibration set that reflects the deployed data distribution; 500 random
training images is small but broad enough here to span Fashion-MNIST's
class and activation-range diversity, which is confirmed by static
quantization matching (and even slightly exceeding) the float32 baseline's
accuracy.

## 5. Deployment recommendation

Every variant above is already far inside the latency budgets used in
Lab 1 (even TinyML's 10 ms) on this CPU, so latency doesn't discriminate
between them here; size is the deciding factor.

- **Cloud** (no real constraint): **pruned** - highest accuracy (0.9277)
  at no size/latency cost over the baseline.
- **Edge** (<=50 MB / <=50 ms): **pruned+quant** - best accuracy of all
  variants (0.9278) at a quarter of the baseline's size (1.21 MB).
- **Mobile** (<=10 MB / <=20 ms): **distilled+quant** - 0.9065 accuracy
  (-1.1pp vs baseline) at 0.12 MB, the best accuracy/size trade-off well
  inside the mobile budget.
- **TinyML** (<=100 KB / <=10 ms): none of this lab's variants fit (the
  smallest, distilled+quant, is ~125 KB); the project's own Lab 3-style
  CNN (`project/results/metrics.json`, 82.8 KB) already meets TinyML's
  budget directly with a simpler, smaller-from-the-start architecture -
  reinforcing Lab 7/8's broader lesson that post-hoc compression of an
  oversized model and training a right-sized model from the start are
  complementary strategies, not substitutes for each other.

## 6. Conclusions

1. Quantization error from manual int-N quantization grows sharply as
   bit width drops (8-bit MSE ~1e-6, 2-bit MSE ~2e-3), and per-channel
   scaling is never worse - and often much better - than per-tensor,
   because it adapts the scale to each output neuron's own weight range
   instead of being dragged by the single largest-magnitude row/channel in
   the whole tensor.
2. Both dynamic and static quantization preserve (and here slightly
   exceed) float32 accuracy while cutting size 3-4x; static quantization
   wins on size because it also quantizes the Conv2d layers that dynamic
   quantization leaves in float32. Neither reliably reduces latency on
   this tiny CPU-bound model - the per-call quantize/dequantize overhead
   can outweigh the lower-precision compute savings at this scale.
3. ONNX Runtime reproduces the PyTorch model within the required 1e-4
   tolerance, and its latency is in the same ballpark as the eager PyTorch
   baseline on CPU (both well under 1ms, with enough run-to-run jitter at
   that scale that neither is reliably faster here). The real payoff of
   export at this model size is the validated numerical agreement itself
   and the ability to run the model outside PyTorch (ONNX Runtime, mobile
   runtimes), not a guaranteed latency win - that would need a larger model
   or a batched workload to show up clearly.
4. Compression techniques compose: pruning plus quantization gives the
   best accuracy of any variant tested (0.9278) at a quarter of the
   baseline's size, and distillation plus quantization gives by far the
   smallest model (0.12 MB) for a modest 1.1pp accuracy cost - which
   variant to deploy is a genuine trade-off decision driven by the target
   platform's constraints, not a single universally "best" choice.
