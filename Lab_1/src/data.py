from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def load_data(random_state=42):
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.30, random_state=random_state, stratify=y)
