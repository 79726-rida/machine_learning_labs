import argparse
import os

import mlflow
import torch
import torch.nn as nn
import yaml

from data import get_dataloaders
from models import build_model
from pipeline import build_optimizer, build_scheduler, evaluate, flatten_config, \
    save_checkpoint, set_seed, train_one_epoch


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def run(config_path="config.yaml"):
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=cfg["data"]["dir"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        seed=cfg["seed"],
    )

    model = build_model(cfg["model"]["name"]).to(device)
    optimizer = build_optimizer(model, cfg["training"])
    scheduler = build_scheduler(optimizer, cfg["training"])
    criterion = nn.CrossEntropyLoss()

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    with mlflow.start_run():
        mlflow.log_params(flatten_config(cfg))

        for epoch in range(1, cfg["training"]["epochs"] + 1):
            train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_acc = evaluate(model, val_loader, device)
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(train_loss)
                else:
                    scheduler.step()

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_acc", val_acc, step=epoch)
            print(f"epoch {epoch}: train_loss={train_loss:.4f} val_acc={val_acc:.4f}")

            if epoch % cfg["checkpoint"]["every"] == 0:
                ckpt_path = os.path.join(cfg["checkpoint"]["dir"], f"epoch_{epoch}.pt")
                save_checkpoint(ckpt_path, model, optimizer, epoch, scheduler)

        test_acc = evaluate(model, test_loader, device)
        mlflow.log_metric("test_acc", test_acc)
        print(f"test_acc={test_acc:.4f}")

        final_ckpt = os.path.join(cfg["checkpoint"]["dir"], "final.pt")
        save_checkpoint(final_ckpt, model, optimizer, cfg["training"]["epochs"], scheduler)
        mlflow.log_artifact(final_ckpt)
        mlflow.log_artifact(config_path)

    return test_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    run(args.config)
