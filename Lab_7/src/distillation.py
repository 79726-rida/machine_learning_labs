import csv

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from data import get_dataloaders
from models import BaselineCNN, StudentCNN, count_parameters
from common import RESULTS_DIR, evaluate, median_single_sample_latency, dense_state_dict_size_bytes
from train_baseline import SEED, set_seed

EPOCHS = 10
LR = 1e-3
T = 4.0
ALPHA = 0.5


def train_plain(student, train_loader, val_loader, device):
    optimizer = optim.Adam(student.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, EPOCHS + 1):
        student.train()
        running_loss, n_batches = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(student(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        val_acc = evaluate(student, val_loader, device)
        print(f"plain epoch {epoch}/{EPOCHS}: train_loss={running_loss / n_batches:.4f} val_acc={val_acc:.4f}")
    return student


def train_distilled(student, teacher, train_loader, val_loader, device):
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    optimizer = optim.Adam(student.parameters(), lr=LR)
    for epoch in range(1, EPOCHS + 1):
        student.train()
        running_loss, n_batches = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            student_logits = student(x)
            with torch.no_grad():
                teacher_logits = teacher(x)

            ce_loss = F.cross_entropy(student_logits, y)
            kd_loss = F.kl_div(
                F.log_softmax(student_logits / T, dim=1),
                F.softmax(teacher_logits / T, dim=1),
                reduction="batchmean",
            ) * (T ** 2)
            loss = ALPHA * ce_loss + (1 - ALPHA) * kd_loss

            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        val_acc = evaluate(student, val_loader, device)
        print(f"distilled epoch {epoch}/{EPOCHS}: train_loss={running_loss / n_batches:.4f} val_acc={val_acc:.4f}")
    return student


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader = get_dataloaders(seed=SEED)
    sample, _ = next(iter(test_loader))
    sample = sample[:1]

    teacher = BaselineCNN().to(device)
    teacher.load_state_dict(torch.load(f"{RESULTS_DIR}/baseline.pt", map_location=device))
    teacher_test_acc = evaluate(teacher, test_loader, device)
    print(f"teacher test_acc={teacher_test_acc:.4f}")

    set_seed(SEED)
    plain_student = StudentCNN().to(device)
    plain_student = train_plain(plain_student, train_loader, val_loader, device)
    plain_test_acc = evaluate(plain_student, test_loader, device)

    set_seed(SEED)
    distilled_student = StudentCNN().to(device)
    distilled_student = train_distilled(distilled_student, teacher, train_loader, val_loader, device)
    distilled_test_acc = evaluate(distilled_student, test_loader, device)

    rows = []
    for name, model, test_acc in [
        ("teacher_baseline", teacher, teacher_test_acc),
        ("student_plain", plain_student, plain_test_acc),
        ("student_distilled", distilled_student, distilled_test_acc),
    ]:
        size_bytes = dense_state_dict_size_bytes(model, f"{RESULTS_DIR}/{name}.pt")
        latency_ms = median_single_sample_latency(model, sample, device) * 1000
        rows.append({
            "model": name,
            "test_acc": round(test_acc, 4),
            "params": count_parameters(model),
            "size_bytes": size_bytes,
            "latency_ms": round(latency_ms, 4),
        })
        print(rows[-1])

    with open(f"{RESULTS_DIR}/distillation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "test_acc", "params", "size_bytes", "latency_ms"])
        writer.writeheader()
        writer.writerows(rows)
