"""Task 2: two-hidden-layer network design.

Architecture: Input 64 -> hidden W -> ReLU -> hidden W -> ReLU -> output 10 -> softmax.

Weight shapes: (64, W), (W, W), (W, 10)
Bias shapes:   (W,), (W,), (10,)
Weights initialised from N(0, 0.01).
"""
import numpy as np


def init_params(input_dim=64, hidden_width=16, output_dim=10, seed=42):
    rng = np.random.default_rng(seed)
    std = 0.01

    W1 = rng.normal(0, std, size=(input_dim, hidden_width))
    b1 = np.zeros(hidden_width)

    W2 = rng.normal(0, std, size=(hidden_width, hidden_width))
    b2 = np.zeros(hidden_width)

    W3 = rng.normal(0, std, size=(hidden_width, output_dim))
    b3 = np.zeros(output_dim)

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}


def check_shapes(params, input_dim=64, hidden_width=16, output_dim=10):
    expected = {
        "W1": (input_dim, hidden_width),
        "b1": (hidden_width,),
        "W2": (hidden_width, hidden_width),
        "b2": (hidden_width,),
        "W3": (hidden_width, output_dim),
        "b3": (output_dim,),
    }
    for name, shape in expected.items():
        actual = params[name].shape
        assert actual == shape, f"{name}: expected {shape}, got {actual}"
    return True


if __name__ == "__main__":
    for W in (16, 64):
        params = init_params(hidden_width=W)
        check_shapes(params, hidden_width=W)
        print(f"W={W}:", {k: v.shape for k, v in params.items()})
