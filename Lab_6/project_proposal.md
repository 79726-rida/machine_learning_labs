# Individual Project Proposal

**Student:** Rida El Kouri (ID: 79726)

## Problem

On-device garment classification: identify the category of a clothing item
from a single grayscale image, suitable for a mobile or embedded retail/
inventory application that must classify items locally, without a network
round-trip to a server.

## Dataset

Fashion-MNIST (`torchvision.datasets.FashionMNIST`): 60,000 training / 10,000
test grayscale 28x28 images across 10 clothing categories. Same dataset
already used in Lab 3 and Lab 6, so the baseline model and training pipeline
are already in place.

## Success metric

- Test accuracy ≥ 88% (the unoptimized CNN baseline from Lab 3/6 already
  reaches 0.8948).
- Single-sample inference latency ≤ 50 ms.
- Model size on disk ≤ 5 MB.

## Deployment constraints

- Latency ≤ 50 ms per single-sample inference.
- Model size ≤ 5 MB.

The Lab 3/6 CNN checkpoint is already small (~0.3 MB) and fast (~1 ms per
sample on CPU), so both budgets are comfortably met even before
optimization; the project will demonstrate that quantization preserves this
margin while further reducing size and latency, rather than being required
to meet the budget in the first place.

## Planned optimization

Post-training quantization of the existing Lab 3/6 CNN: convert the
trained float32 weights to int8 using PyTorch's dynamic/static
quantization (`torch.ao.quantization`), re-measure test accuracy,
single-sample latency, and model size on the quantized model, and compare
against the float32 baseline to quantify the accuracy/size/latency
trade-off.
