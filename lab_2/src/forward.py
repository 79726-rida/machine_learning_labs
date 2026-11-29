"""Tasks 3-4: forward pass layer by layer, and cross-entropy loss."""
import numpy as np

from src.data import load_data
from src.network import init_params


def relu(Z):
    return np.maximum(0, Z)


def softmax(Z):
    Z_shifted = Z - np.max(Z, axis=1, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)


def forward(params, X):
    Z1 = X @ params["W1"] + params["b1"]
    A1 = relu(Z1)

    Z2 = A1 @ params["W2"] + params["b2"]
    A2 = relu(Z2)

    Z3 = A2 @ params["W3"] + params["b3"]
    A3 = softmax(Z3)

    cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "Z3": Z3, "A3": A3}
    return A3, cache


def cross_entropy_loss(probs, y_onehot, eps=1e-12):
    n = probs.shape[0]
    log_likelihood = np.sum(y_onehot * np.log(probs + eps), axis=1)
    return -np.mean(log_likelihood)


if __name__ == "__main__":
    X_train, X_test, y_train_oh, y_test_oh, y_train, y_test = load_data()
    params = init_params(hidden_width=16)

    probs, cache = forward(params, X_train)
    print("output shape:", probs.shape)
    row_sums = probs.sum(axis=1)
    print("max |row_sum - 1|:", np.max(np.abs(row_sums - 1)))
    assert probs.shape == (X_train.shape[0], 10)
    assert np.allclose(row_sums, 1.0, atol=1e-6)

    loss = cross_entropy_loss(probs, y_train_oh)
    print("untrained loss:", loss, " (expected ~ ln(10) =", np.log(10), ")")
