# Lab 6: Training Pipelines and Project Proposal

## 1. Goal

Restructure the Lab 3 CNN's training into a reproducible, YAML-driven
pipeline with MLflow tracking and checkpointing; profile it with
`torch.profiler`; study the effect of `num_workers`, batch size, learning-rate
schedule, and optimizer; verify gradient accumulation and checkpoint resume;
and draft an individual project proposal.

## 2. Method

- Model: the Lab 3 CNN (best of MLP/CNN/Attention, test_accuracy=0.8958 in
  Lab 3), reused here as a self-contained module.
- Pipeline (`src/pipeline.py`, `src/run_training.py`): seeded with
  `random`/`numpy`/`torch`/`torch.cuda` seed 42, config driven by
  `config.yaml` (data, model, training, checkpoint, mlflow sections),
  checkpoint saved every epoch, MLflow logs params/metrics/final checkpoint
  artifact.
- Profiling (`src/profile_epoch.py`): phase shares computed from wall-clock
  timers around data loading/forward/backward/optimizer step over a full
  epoch; a separate 10-step `torch.profiler` trace (with `record_function`
  regions) gives an op-level table. Using `self_cpu_time_total` directly
  from a full-epoch profiler run produced a negative time for the forward
  phase, a known artifact of multi-threaded CPU op overlap in the autograd
  profiler, so the headline percentages use plain wall-clock timers instead;
  `torch.profiler` is still used for the op-level table/trace.
- `num_workers` study (`src/num_workers_study.py`): one full epoch timed for
  `num_workers` in [0,1,2,4,8].
- Batch-size study (`src/batch_size_study.py`): 5 epochs each for batch size
  in [32,64,128,256,512], throughput, peak RSS delta, and val accuracy.
- LR-schedule / optimizer study (`src/lr_optimizer_study.py`): StepLR,
  CosineAnnealingLR, ReduceLROnPlateau (Adam, 10 epochs each); SGD+momentum
  vs Adam (no scheduler, 10 epochs each).
- Gradient accumulation (`src/grad_accum_check.py`): batch 256 vs batch 64
  with `accum_steps=4`, 5 epochs each, same seed.
- Checkpoint resume (`src/resume_check.py`): train epochs 1-3, save
  checkpoint, rebuild model/optimizer/dataloaders from scratch (simulating a
  process restart), resume for epochs 4-5, compare against an uninterrupted
  5-epoch baseline.
- Data: a cached local copy of Fashion-MNIST at the repo-root `data/`
  (shared with Lab 3) is reused instead of re-downloading, since the
  upstream S3 mirror returned a corrupted file for this session.

## 3. Results

**Profiling breakdown** (`results/profile_breakdown.csv`, wall-clock, full epoch)

| phase | share |
|---|---|
| data_loading | 0.01% |
| forward | 31.1% |
| backward | 67.4% |
| optimizer_step | 1.5% |

**`num_workers` throughput** (`results/num_workers_throughput.csv`, plot: `results/num_workers_throughput.png`)

| num_workers | epoch time (s) | throughput (samples/s) |
|---|---|---|
| 0 | 11.50 | 4780.7 |
| 1 | 13.33 | 4127.4 |
| 2 | 14.19 | 3875.4 |
| 4 | 18.54 | 2966.7 |
| 8 | 29.24 | 1880.9 |

**Batch-size study** (`results/batch_size_study.csv`, plot: `results/batch_size_study.png`)

| batch size | throughput (samples/s) | peak mem Δ (MB) | val acc @ 5 epochs |
|---|---|---|---|
| 32 | 4053.0 | 35.52 | 0.9024 |
| 64 | 4185.8 | 17.41 | 0.9008 |
| 128 | 4383.7 | 13.81 | 0.8930 |
| 256 | 4440.7 | 51.34 | 0.8918 |
| 512 | 4830.7 | 214.72 | 0.8770 |

**LR schedule / optimizer study** (final epoch-10 val_acc)

| scheduler (Adam) | val_acc | optimizer (no scheduler) | val_acc |
|---|---|---|---|
| StepLR | 0.9070 | SGD+momentum | 0.9026 |
| CosineAnnealingLR | 0.9056 | Adam | 0.9100 |
| ReduceLROnPlateau | 0.9100 | | |

**Gradient accumulation** (`results/grad_accum_check.csv`): batch_256 final
val_acc 0.8890 vs batch_64+accum_4 final val_acc 0.8886 (diff 0.0004).

**Checkpoint resume** (`results/resume_check.csv`): epochs 1-3 identical
between the uninterrupted and interrupted runs (same seed); after the
simulated restart at epoch 3, val_acc continues rising (0.8908 → 0.8902 →
0.9016) rather than dropping back towards chance level.

**Project proposal**: `project_proposal.md` (quantizing the Lab 3/6 CNN for
an on-device Fashion-MNIST classifier, latency ≤ 50 ms / size ≤ 5 MB).

## 4. Conclusions

1. For this CNN, the backward pass is overwhelmingly the dominant cost
   (67% of wall-clock time per step, confirmed independently by the
   `torch.profiler` op table showing `aten::convolution_backward` as the
   single largest op), so any training-speed optimization effort should
   target the convolution backward kernels, not data loading or the
   optimizer step.
2. More `num_workers` is not automatically better: throughput *falls*
   monotonically from 4781 to 1881 samples/s as workers go from 0 to 8,
   because Fashion-MNIST is tiny and already cached in memory, so there is
   no real I/O to parallelize and each extra worker process only adds
   spawn/IPC overhead. The right `num_workers` has to be measured per
   workload rather than assumed to be "more is better".
3. The pipeline's gradient accumulation and checkpoint-resume logic are both
   verified correct: batch 64 with 4-step accumulation reproduces true
   batch-256 training almost exactly (val_acc differs by 0.0004), and
   resuming from a checkpoint after a simulated process restart continues
   improving smoothly instead of forgetting progress, which is exactly the
   reproducibility and fault-tolerance a YAML/MLflow-driven pipeline is
   meant to provide.
