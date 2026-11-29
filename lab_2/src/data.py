"""Task 1: load_digits, scale inputs, one-hot encode labels, stratified 70/30 split."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def one_hot(y, num_classes=10):
    out = np.zeros((y.shape[0], num_classes))
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def load_data(random_state=42):
    digits = load_digits()
    X = digits.data / 16.0  # scale inputs by dividing by 16
    y = digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=random_state, stratify=y
    )

    y_train_oh = one_hot(y_train)
    y_test_oh = one_hot(y_test)

    return X_train, X_test, y_train_oh, y_test_oh, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train_oh, y_test_oh, y_train, y_test = load_data()
    print("X_train:", X_train.shape, "X_test:", X_test.shape)
    print("y_train_oh:", y_train_oh.shape, "y_test_oh:", y_test_oh.shape)
    print("X min/max:", X_train.min(), X_train.max())
    print("one-hot row sums == 1:", np.allclose(y_train_oh.sum(axis=1), 1.0))
