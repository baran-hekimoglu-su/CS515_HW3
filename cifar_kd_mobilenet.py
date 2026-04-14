
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ptflops import get_model_complexity_info

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from models.mobilenet import MobileNetV2


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
NUM_CLASSES = 10


# -----------------------------
# Teacher model
# -----------------------------
def build_teacher(option: str, architecture: str = "resnet18") -> nn.Module:
    architecture = architecture.lower()
    if architecture != "resnet18":
        raise ValueError("This script currently implements ResNet-18 teachers only.")

    model = models.resnet18(weights=None)

    if option == "B":
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()

    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def get_transforms(option: str):
    image_size = 224 if option == "A" else 32

    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)) if image_size != 32 else transforms.Lambda(lambda x: x),
        transforms.RandomCrop(image_size, padding=16 if image_size == 224 else 4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)) if image_size != 32 else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    return train_transform, test_transform, image_size


# -----------------------------
# Distillation
# -----------------------------
def kd_loss(student_logits, teacher_logits, labels, temperature=4.0, alpha=0.7):
    ce = F.cross_entropy(student_logits, labels)
    kd = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature ** 2)
    loss = alpha * kd + (1 - alpha) * ce
    return loss, ce.detach(), kd.detach()


def train_one_epoch(student, teacher, loader, optimizer, device, temperature, alpha):
    student.train()
    teacher.eval()

    total = 0
    correct = 0
    running_loss = 0.0
    running_ce = 0.0
    running_kd = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            teacher_logits = teacher(images)

        optimizer.zero_grad()
        student_logits = student(images)
        loss, ce_part, kd_part = kd_loss(student_logits, teacher_logits, labels, temperature, alpha)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        running_ce += ce_part.item() * images.size(0)
        running_kd += kd_part.item() * images.size(0)

        preds = student_logits.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    return (
        running_loss / total,
        running_ce / total,
        running_kd / total,
        100.0 * correct / total,
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0
    correct = 0
    running_loss = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = F.cross_entropy(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    return running_loss / total, 100.0 * correct / total


# Complexity using ptflops
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def estimate_flops_with_ptflops(model, input_size):
    model_cpu = model.cpu()
    macs, params = get_model_complexity_info(
        model_cpu,
        (3, input_size, input_size),
        as_strings=False,
        print_per_layer_stat=False,
        verbose=False,
    )
    # ptflops reports MACs; convert to FLOPs approximately as 2 * MACs
    flops = 2 * macs
    return flops, params


# Plotting
def save_training_curves(history, out_dir: Path):
    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="train loss")
    plt.plot(epochs, history["test_loss"], label="test loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Student training/test loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_acc"], label="train acc")
    plt.plot(epochs, history["test_acc"], label="test acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Student training/test accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curve.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["ce_loss"], label="CE term")
    plt.plot(epochs, history["kd_loss"], label="KD term")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Distillation loss components")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "distillation_terms.png", dpi=180, bbox_inches="tight")
    plt.close()


def save_complexity_plot(teacher_params, student_params, teacher_flops, student_flops, out_dir: Path):
    labels = ["Teacher", "Student"]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, [teacher_params, student_params])
    plt.ylabel("Parameters")
    plt.title("Model parameter comparison")
    plt.tight_layout()
    plt.savefig(out_dir / "params_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.bar(labels, [teacher_flops, student_flops])
    plt.ylabel("Approx. FLOPs per forward pass")
    plt.title("Model FLOPs comparison")
    plt.tight_layout()
    plt.savefig(out_dir / "flops_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--teacher-option", choices=["A", "B"], default="B")
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--save-path", default="student_mobilenet_kd.pt")
    parser.add_argument("--output-dir", default="./kd_outputs")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_transform, test_transform, input_size = get_transforms(args.teacher_option)

    train_dataset = torchvision.datasets.CIFAR10(
        root=args.data_root,
        train=True,
        download=True,
        transform=train_transform,
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=args.data_root,
        train=False,
        download=True,
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True
    )

    teacher = build_teacher(args.teacher_option, args.arch).to(device)
    teacher.load_state_dict(torch.load(args.teacher_checkpoint, map_location=device))
    teacher.eval()

    student = MobileNetV2(num_classes=NUM_CLASSES).to(device)

    # If teacher uses resized 224x224 inputs, student still receives the same transformed tensors.
    # The provided MobileNetV2 is CIFAR-oriented but can still run on larger inputs due to conv/global structure.

    optimizer = optim.Adam(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    history = {
        "train_loss": [],
        "ce_loss": [],
        "kd_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }

    best_acc = 0.0

    if not args.eval_only:
        for epoch in range(args.epochs):
            train_loss, ce_part, kd_part, train_acc = train_one_epoch(
                student, teacher, train_loader, optimizer, device, args.temperature, args.alpha
            )
            test_loss, test_acc = evaluate(student, test_loader, device)
            scheduler.step()

            history["train_loss"].append(train_loss)
            history["ce_loss"].append(ce_part)
            history["kd_loss"].append(kd_part)
            history["train_acc"].append(train_acc)
            history["test_loss"].append(test_loss)
            history["test_acc"].append(test_acc)

            print(
                f"Epoch [{epoch + 1}/{args.epochs}] | "
                f"train loss: {train_loss:.4f} (CE={ce_part:.4f}, KD={kd_part:.4f}) | "
                f"train acc: {train_acc:.2f}% | "
                f"test loss: {test_loss:.4f} | test acc: {test_acc:.2f}%"
            )

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(student.state_dict(), args.save_path)

        print(f"Best student CIFAR-10 accuracy: {best_acc:.2f}%")
        save_training_curves(history, out_dir)
    else:
        student.load_state_dict(torch.load(args.save_path, map_location=device))

    if Path(args.save_path).exists():
        student.load_state_dict(torch.load(args.save_path, map_location=device))

    final_loss, final_acc = evaluate(student, test_loader, device)
    print(f"Final student CIFAR-10 loss: {final_loss:.4f}")
    print(f"Final student CIFAR-10 accuracy: {final_acc:.2f}%")

    teacher_params = count_parameters(teacher)
    student_params = count_parameters(student)
    teacher_flops, _ = estimate_flops_with_ptflops(teacher, input_size)
    student_flops, _ = estimate_flops_with_ptflops(student, input_size)

    teacher = teacher.to(device)
    student = student.to(device)

    save_complexity_plot(teacher_params, student_params, teacher_flops, student_flops, out_dir)

    with open(out_dir / "summary.txt", "w") as f:
        f.write(f"Teacher checkpoint: {args.teacher_checkpoint}\n")
        f.write(f"Teacher option: {args.teacher_option}\n")
        f.write(f"Teacher params: {teacher_params}\n")
        f.write(f"Student params: {student_params}\n")
        f.write(f"Teacher approx FLOPs: {teacher_flops}\n")
        f.write(f"Student approx FLOPs: {student_flops}\n")
        f.write(f"Final student CIFAR-10 loss: {final_loss:.4f}\n")
        f.write(f"Final student CIFAR-10 accuracy: {final_acc:.2f}%\n")

    print("\nComplexity comparison")
    print("-" * 40)
    print(f"Teacher params: {teacher_params:,}")
    print(f"Student params: {student_params:,}")
    print(f"Teacher approx FLOPs: {teacher_flops:,}")
    print(f"Student approx FLOPs: {student_flops:,}")
    print(f"\nSaved outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
