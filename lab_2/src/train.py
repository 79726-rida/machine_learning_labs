import numpy as np

from src.forward import forward, cross_entropy_loss
from src.backward import backward


def accuracy(params, X, y_labels):
    probs, _ = forward(params, X)
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y_labels)


def sgd_update(params, grads, lr):
    for k in params:
        params[k] = params[k] - lr * grads[k]
    return params


def train(params, X_train, y_train_oh, y_train_labels, X_test, y_test_oh, y_test_labels,
          lr, epochs=50, batch_size=32, seed=0):
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    history = {"epoch": [], "train_loss": [], "train_acc": [], "test_acc": []}

    for epoch in range(epochs):
        perm = rng.permutation(n)
        X_shuf, Y_shuf = X_train[perm], y_train_oh[perm]

        epoch_losses = []
        for start in range(0, n, batch_size):
            X_batch = X_shuf[start:start + batch_size]
            Y_batch = Y_shuf[start:start + batch_size]

            probs, cache = forward(params, X_batch)
            loss = cross_entropy_loss(probs, Y_batch)
            epoch_losses.append(loss)

            grads = backward(params, cache, Y_batch)
            sgd_update(params, grads, lr)

        train_loss = np.mean(epoch_losses)
        train_acc = accuracy(params, X_train, y_train_labels)
        test_acc = accuracy(params, X_test, y_test_labels)

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(f"epoch {epoch + 1:3d}/{epochs}  loss={train_loss:.4f}  "
              f"train_acc={train_acc:.4f}  test_acc={test_acc:.4f}")

    return params, history
