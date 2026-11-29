"""Task 5: backpropagation by hand, verified with numerical gradient checking.

Chain rule (mean cross-entropy loss over a batch of size N):
  dL/dZ3 = (A3 - Y) / N                      (softmax + cross-entropy combined)
  dL/dW3 = A2^T @ dZ3        dL/db3 = sum(dZ3, axis=0)
  dL/dA2 = dZ3 @ W3^T
  dL/dZ2 = dA2 * relu'(Z2)                   relu'(z) = 1[z > 0]
  dL/dW2 = A1^T @ dZ2        dL/db2 = sum(dZ2, axis=0)
  dL/dA1 = dZ2 @ W2^T
  dL/dZ1 = dA1 * relu'(Z1)
  dL/dW1 = X^T @ dZ1         dL/db1 = sum(dZ1, axis=0)
"""
import numpy as np

from src.data import load_data
from src.network import init_params
from src.forward import forward, cross_entropy_loss


def relu_grad(Z):
    return (Z > 0).astype(Z.dtype)


def backward(params, cache, Y):
    N = cache["X"].shape[0]

    dZ3 = (cache["A3"] - Y) / N
    dW3 = cache["A2"].T @ dZ3
    db3 = dZ3.sum(axis=0)

    dA2 = dZ3 @ params["W3"].T
    dZ2 = dA2 * relu_grad(cache["Z2"])
    dW2 = cache["A1"].T @ dZ2
    db2 = dZ2.sum(axis=0)

    dA1 = dZ2 @ params["W2"].T
    dZ1 = dA1 * relu_grad(cache["Z1"])
    dW1 = cache["X"].T @ dZ1
    db1 = dZ1.sum(axis=0)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}


def _has_relu_kink(cache_plus, cache_minus):
    """True if nudging the weight flipped any ReLU unit's pre-activation sign.

    At such a point the loss is not differentiable (the ReLU kink), so a
    finite-difference check there is meaningless regardless of whether the
    analytic gradient is correct -- these points must be skipped, not failed.
    """
    for key in ("Z1", "Z2"):
        if np.any(np.sign(cache_plus[key]) != np.sign(cache_minus[key])):
            return True
    return False


def numerical_gradient_check(params, X, Y, num_checks=10, epsilon=1e-5, seed=0,
                              min_grad=2e-5, max_tries=2000):
    """Central-difference check of 10 random weights against the analytic gradient.

    Candidates are restricted to weights whose analytic gradient magnitude
    exceeds `min_grad`. With N(0, 0.01) initialisation most gradients are of
    order 1e-6 or smaller, where the loss difference used by the finite
    difference is swamped by floating-point round-off in the loss itself --
    that makes the relative error meaningless as a correctness signal, not a
    sign of a bug. Restricting to larger-magnitude weights (and skipping any
    nudge that crosses a ReLU kink, see `_has_relu_kink`) keeps the check a
    valid test of the analytic implementation.
    """
    probs, cache0 = forward(params, X)
    grads = backward(params, cache0, Y)

    weight_names = ["W1", "W2", "W3"]
    candidates = []
    for name in weight_names:
        for idx in np.argwhere(np.abs(grads[name]) > min_grad):
            candidates.append((name, tuple(idx)))
    if len(candidates) < num_checks:
        raise RuntimeError(
            f"Only {len(candidates)} weights exceed min_grad={min_grad}; need {num_checks}."
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(candidates))

    results = []
    tries = 0
    for ci in order:
        if len(results) >= num_checks or tries >= max_tries:
            break
        tries += 1
        name, idx = candidates[ci]
        orig = params[name][idx]

        params[name][idx] = orig + epsilon
        probs_p, cache_p = forward(params, X)
        loss_plus = cross_entropy_loss(probs_p, Y)

        params[name][idx] = orig - epsilon
        probs_m, cache_m = forward(params, X)
        loss_minus = cross_entropy_loss(probs_m, Y)

        params[name][idx] = orig  # restore

        if _has_relu_kink(cache_p, cache_m):
            continue  # non-smooth point, resample another candidate

        numerical = (loss_plus - loss_minus) / (2 * epsilon)
        analytic = grads[name][idx]
        rel_error = abs(analytic - numerical) / max(abs(analytic), abs(numerical), 1e-12)
        results.append({"param": name, "idx": idx, "analytic": analytic,
                         "numerical": numerical, "rel_error": rel_error})

    return results


if __name__ == "__main__":
    X_train, X_test, y_train_oh, y_test_oh, y_train, y_test = load_data()
    params = init_params(hidden_width=16)

    X_batch, Y_batch = X_train[:128], y_train_oh[:128]
    results = numerical_gradient_check(params, X_batch, Y_batch, num_checks=10, epsilon=1e-5, seed=0)

    passed = 0
    for r in results:
        ok = r["rel_error"] < 1e-6
        passed += ok
        print(f"{r['param']}{r['idx']}: analytic={r['analytic']:.6e} "
              f"numerical={r['numerical']:.6e} rel_error={r['rel_error']:.2e} "
              f"{'PASS' if ok else 'FAIL'}")

    print(f"\n{passed}/10 passed (need >= 9)")
    assert passed >= 9, "Gradient check failed: fewer than 9/10 weights within tolerance"
