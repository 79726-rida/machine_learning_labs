# Data Card: Fashion-MNIST

## Source
- Fetched via `torchvision.datasets.FashionMNIST` (same cached copy shared
  with Lab 3/6/7 at the repo-root `data/`).
- Original source: Zalando Research, released as a drop-in MNIST
  replacement.

## License
- MIT License (Zalando Research).

## Size
- Raw: 60,000 train images / 10,000 test images, 28x28 grayscale, 10
  balanced clothing classes.
- Project split (leakage-free, same seed as Lab 3/6/7): 55,000 train /
  5,000 validation (random split of the official train set) / 10,000 test
  (official test set, untouched).

## Known biases
- Single low-resolution grayscale domain (28x28); a model trained here
  will not transfer to photos of real garments (lighting, color, pose,
  background) without further adaptation.
- Class boundaries between visually similar categories (e.g. "shirt" vs
  "T-shirt/top" vs "coat") are inherently ambiguous even for a human
  labeler, which caps achievable accuracy independent of model quality.

## Privacy concerns
- None: synthetic/catalog-style product images, no personal or
  identifiable data.

## Reproducibility
- `cd project/src && python validate.py` reproduces the validation report;
  `python train_baseline.py` reproduces the baseline checkpoint and
  `results/metrics.json` from the fixed seed (42).
