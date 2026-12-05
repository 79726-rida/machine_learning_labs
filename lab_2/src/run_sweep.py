import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_data
from src.network import init_params
from src.train import train

LRS = [0.001, 0.01, 0.1]
WIDTHS = [16, 64]
EPOCHS = 50
BATCH_SIZE = 32

if __name__ == "__main__":
    X_train, X_test, y_train_oh, y_test_oh, y_train, y_test = load_data()

    fig, ax = plt.subplots(figsize=(8, 6))
    final_acc = {}
    trained_params = {}

    for width in WIDTHS:
        for lr in LRS:
            params = init_params(hidden_width=width)
            params, history = train(
                params, X_train, y_train_oh, y_train, X_test, y_test_oh, y_test,
                lr=lr, epochs=EPOCHS, batch_size=BATCH_SIZE,
            )
            label = f"W={width}, lr={lr}"
            ax.plot(history["epoch"], history["train_loss"], label=label)
            final_acc[(width, lr)] = history["test_acc"][-1]
            trained_params[(width, lr)] = params
            print(f"{label}: final test acc = {final_acc[(width, lr)]:.4f}")

    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss")
    ax.set_title("Training loss by learning rate and hidden width")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/loss_curves.png", dpi=150)

    print("\nfinal test accuracy:")
    for (width, lr), acc in final_acc.items():
        print(f"  W={width:3d}  lr={lr:<6}  acc={acc:.4f}")

    with open("results/sweep_accuracy.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["hidden_width", "lr", "final_test_acc"])
        for (width, lr), acc in final_acc.items():
            writer.writerow([width, lr, f"{acc:.6f}"])

    best_key = max(final_acc, key=final_acc.get)
    best_width, best_lr = best_key
    np.savez(
        "results/model_best.npz",
        hidden_width=best_width,
        lr=best_lr,
        test_acc=final_acc[best_key],
        **trained_params[best_key],
    )
    print(f"\nbest config: W={best_width}, lr={best_lr}, test_acc={final_acc[best_key]:.4f} "
          f"-> saved to results/model_best.npz")
