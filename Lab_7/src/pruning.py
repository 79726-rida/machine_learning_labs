import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def get_prunable_modules(model):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def apply_global_magnitude_prune(model, amount):
    if amount <= 0:
        return
    prune.global_unstructured(get_prunable_modules(model), pruning_method=prune.L1Unstructured, amount=amount)


def apply_layerwise_magnitude_prune(model, amount):
    if amount <= 0:
        return
    for module, name in get_prunable_modules(model):
        prune.l1_unstructured(module, name=name, amount=amount)


def apply_structured_prune(model, amount):
    if amount <= 0:
        return
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)


def remove_pruning_reparam(model):
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)) and prune.is_pruned(module):
            prune.remove(module, "weight")


def compute_sparsity(model):
    total, zeros = 0, 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            w = module.weight
            total += w.numel()
            zeros += (w == 0).sum().item()
    return zeros / total if total > 0 else 0.0


def load_baseline_copy(baseline_ckpt_path, model_cls):
    model = model_cls()
    model.load_state_dict(torch.load(baseline_ckpt_path, map_location="cpu"))
    return model
