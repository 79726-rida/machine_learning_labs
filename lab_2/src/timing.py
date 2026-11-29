import time
import numpy as np

from src.data import load_data
from src.network import init_params
from src.forward import forward, cross_entropy_loss
from src.backward import backward

N_RUNS = 100

if __name__ == "__main__":
    X_train, X_test, y_train_oh, y_test_oh, y_train, y_test = load_data()
    params = init_params(hidden_width=64)
    X_batch, Y_batch = X_train[:32], y_train_oh[:32]

    fwd_times = []
    bwd_times = []

    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        probs, cache = forward(params, X_batch)
        t1 = time.perf_counter()
        fwd_times.append(t1 - t0)

        t0 = time.perf_counter()
        backward(params, cache, Y_batch)
        t1 = time.perf_counter()
        bwd_times.append(t1 - t0)

    fwd_median = np.median(fwd_times) * 1000
    bwd_median = np.median(bwd_times) * 1000

    print(f"forward median:  {fwd_median:.4f} ms")
    print(f"backward median: {bwd_median:.4f} ms")
    print(f"backward / forward ratio: {bwd_median / fwd_median:.2f}x")
