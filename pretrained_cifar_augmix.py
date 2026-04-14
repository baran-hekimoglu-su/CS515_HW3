
import argparse
import os
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from tqdm.auto import tqdm


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR10_CLASSES = 10


# CIFAR-10-C loader
class CIFAR10C(Dataset):
    def __init__(self, root: str, corruption: str, severity: int, transform=None):
        self.root = Path(root)
        self.corruption = corruption
        self.severity = severity
        self.transform = transform

        if severity < 1 or severity > 5:
            raise ValueError("severity must be in [1, 5]")

        corruption_path = self.root / f"{corruption}.npy"
        labels_path = self.root / "labels.npy"
        if not corruption_path.exists() or not labels_path.exists():
            raise FileNotFoundError(
                f"Missing CIFAR-10-C files in {self.root}. "
                "Place labels.npy and corruption .npy files there."
            )

        data = np.load(corruption_path)
        labels = np.load(labels_path)

        start = (severity - 1) * 10000
        end = severity * 10000
        self.data = data[start:end]
        self.targets = labels[start:end]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx: int):
        image = Image.fromarray(self.data[idx])
        label = int(self.targets[idx])
        if self.transform is not None:
            image = self.transform(image)
        return image, label


# AugMix ops
def int_parameter(level: int, maxval: float) -> int:
    return int(level * maxval / 10)

def float_parameter(level: int, maxval: float) -> float:
    return float(level) * maxval / 10.0

def sample_level(n: int) -> float:
    return np.random.uniform(0.1, n)

def autocontrast(pil_img: Image.Image, _level: int) -> Image.Image:
    return ImageOps.autocontrast(pil_img)

def equalize(pil_img: Image.Image, _level: int) -> Image.Image:
    return ImageOps.equalize(pil_img)

def posterize(pil_img: Image.Image, level: int) -> Image.Image:
    level = int_parameter(sample_level(level), 4)
    return ImageOps.posterize(pil_img, max(1, 4 - level))

def rotate(pil_img: Image.Image, level: int) -> Image.Image:
    degrees = int_parameter(sample_level(level), 30)
    if np.random.rand() > 0.5:
        degrees = -degrees
    return pil_img.rotate(degrees)

def solarize(pil_img: Image.Image, level: int) -> Image.Image:
    level = int_parameter(sample_level(level), 256)
    return ImageOps.solarize(pil_img, 256 - level)

def shear_x(pil_img: Image.Image, level: int) -> Image.Image:
    level = float_parameter(sample_level(level), 0.3)
    if np.random.rand() > 0.5:
        level = -level
    return pil_img.transform(
        pil_img.size, Image.AFFINE, (1, level, 0, 0, 1, 0), resample=Image.BILINEAR
    )

def shear_y(pil_img: Image.Image, level: int) -> Image.Image:
    level = float_parameter(sample_level(level), 0.3)
    if np.random.rand() > 0.5:
        level = -level
    return pil_img.transform(
        pil_img.size, Image.AFFINE, (1, 0, 0, level, 1, 0), resample=Image.BILINEAR
    )

def translate_x(pil_img: Image.Image, level: int) -> Image.Image:
    level = int_parameter(sample_level(level), pil_img.size[0] / 3)
    if np.random.rand() > 0.5:
        level = -level
    return pil_img.transform(
        pil_img.size, Image.AFFINE, (1, 0, level, 0, 1, 0), resample=Image.BILINEAR
    )

def translate_y(pil_img: Image.Image, level: int) -> Image.Image:
    level = int_parameter(sample_level(level), pil_img.size[1] / 3)
    if np.random.rand() > 0.5:
        level = -level
    return pil_img.transform(
        pil_img.size, Image.AFFINE, (1, 0, 0, 0, 1, level), resample=Image.BILINEAR
    )


AUGMIX_OPS = [
    autocontrast,
    equalize,
    posterize,
    rotate,
    solarize,
    shear_x,
    shear_y,
    translate_x,
    translate_y,
]


def preprocess_for_option(image_size: int) -> Callable:
    resize_tf = transforms.Resize((image_size, image_size)) if image_size != 32 else transforms.Lambda(lambda x: x)
    return transforms.Compose([
        resize_tf,
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def augmix_image(
        image: Image.Image,
        preprocess: Callable,
        severity: int = 3,
        width: int = 3,
        depth: int = -1,
        alpha: float = 1.0,
) -> torch.Tensor:
    ws = np.float32(np.random.dirichlet([alpha] * width))
    m = np.float32(np.random.beta(alpha, alpha))

    mix = torch.zeros_like(preprocess(image))

    for i in range(width):
        image_aug = image.copy()
        d = depth if depth > 0 else np.random.randint(1, 4)
        for _ in range(d):
            op = np.random.choice(AUGMIX_OPS)
            image_aug = op(image_aug, severity)
        mix += ws[i] * preprocess(image_aug)

    mixed = m * preprocess(image) + (1 - m) * mix
    return mixed


# Dataset wrappers
class StandardTrainDataset(Dataset):
    def __init__(self, base_dataset, option: str):
        self.base_dataset = base_dataset
        self.option = option
        self.image_size = 224 if option == "A" else 32
        self.preprocess = preprocess_for_option(self.image_size)
        self.base_aug = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)) if self.image_size != 32 else transforms.Lambda(lambda x: x),
            transforms.RandomCrop(self.image_size, padding=16 if self.image_size == 224 else 4),
            transforms.RandomHorizontalFlip(),
        ])

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        image = self.base_aug(image)
        image = self.preprocess(image)
        return image, label


class AugMixTrainDataset(Dataset):
    def __init__(self, base_dataset, option: str, severity: int = 3, width: int = 3, depth: int = -1, alpha: float = 1.0):
        self.base_dataset = base_dataset
        self.option = option
        self.image_size = 224 if option == "A" else 32
        self.preprocess = preprocess_for_option(self.image_size)
        self.base_aug = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)) if self.image_size != 32 else transforms.Lambda(lambda x: x),
            transforms.RandomCrop(self.image_size, padding=16 if self.image_size == 224 else 4),
            transforms.RandomHorizontalFlip(),
        ])
        self.severity = severity
        self.width = width
        self.depth = depth
        self.alpha = alpha

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        image = self.base_aug(image)
        clean = self.preprocess(image)
        aug1 = augmix_image(image, self.preprocess, self.severity, self.width, self.depth, self.alpha)
        aug2 = augmix_image(image, self.preprocess, self.severity, self.width, self.depth, self.alpha)
        return clean, aug1, aug2, label


# Model
def build_model(option: str, architecture: str = "resnet18") -> nn.Module:
    architecture = architecture.lower()
    if architecture != "resnet18":
        raise ValueError("This script currently implements ResNet-18 only.")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    if option == "A":
        for name, param in model.named_parameters():
            if not name.startswith("layer4") and not name.startswith("fc"):
                param.requires_grad = False
    elif option == "B":
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError("option must be 'A' or 'B'")

    model.fc = nn.Linear(model.fc.in_features, CIFAR10_CLASSES)
    return model


def create_dataloaders(data_root: str, option: str, batch_size: int, workers: int, use_augmix: bool,
                       augmix_severity: int, augmix_width: int, augmix_depth: int, augmix_alpha: float):
    base_train = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=None)
    test_size = 224 if option == "A" else 32

    test_transform = transforms.Compose([
        transforms.Resize((test_size, test_size)) if test_size != 32 else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    test_dataset = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_transform)

    if use_augmix:
        train_dataset = AugMixTrainDataset(
            base_train, option,
            severity=augmix_severity, width=augmix_width, depth=augmix_depth, alpha=augmix_alpha
        )
    else:
        train_dataset = StandardTrainDataset(base_train, option)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, test_loader, test_transform


# Train / Test
def jsd_loss(logits_clean, logits_aug1, logits_aug2):
    p_clean = F.softmax(logits_clean, dim=1)
    p_aug1 = F.softmax(logits_aug1, dim=1)
    p_aug2 = F.softmax(logits_aug2, dim=1)
    p_mixture = torch.clamp((p_clean + p_aug1 + p_aug2) / 3.0, 1e-7, 1.0).log()

    loss = (
                   F.kl_div(p_mixture, p_clean, reduction="batchmean") +
                   F.kl_div(p_mixture, p_aug1, reduction="batchmean") +
                   F.kl_div(p_mixture, p_aug2, reduction="batchmean")
           ) / 3.0
    return loss


def train_one_epoch_standard(model, loader, criterion, optimizer, device):
    model.train()
    total = 0
    correct = 0
    running_loss = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    return running_loss / total, 100.0 * correct / total


def train_one_epoch_augmix(model, loader, criterion, optimizer, device, jsd_lambda: float = 12.0):
    model.train()
    total = 0
    correct = 0
    running_loss = 0.0

    for clean, aug1, aug2, labels in loader:
        clean = clean.to(device, non_blocking=True)
        aug1 = aug1.to(device, non_blocking=True)
        aug2 = aug2.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        logits_clean = model(clean)
        logits_aug1 = model(aug1)
        logits_aug2 = model(aug2)

        ce = criterion(logits_clean, labels)
        consistency = jsd_loss(logits_clean, logits_aug1, logits_aug2)
        loss = ce + jsd_lambda * consistency

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * clean.size(0)
        preds = logits_clean.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, desc: str = "Evaluating") -> Tuple[float, float]:
    model.eval()
    total = 0
    correct = 0
    running_loss = 0.0

    progress = tqdm(loader, desc=desc, leave=False)
    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()

        progress.set_postfix(acc=f"{100.0 * correct / max(total, 1):.2f}%")

    return running_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate_cifar10c(model, cifar10c_root: str, transform, batch_size: int, workers: int, device, criterion):
    corruptions = [
        "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
        "motion_blur", "zoom_blur", "snow", "frost", "fog",
        "brightness", "contrast", "elastic_transform", "pixelate", "jpeg_compression",
    ]

    results = {}
    all_scores = []
    outer = tqdm(corruptions, desc="Testing CIFAR-10-C", leave=True)

    for corruption in outer:
        corruption_scores = []
        severity = 3
        outer.set_postfix(current=f"{corruption} s={severity}")
        ds = CIFAR10C(cifar10c_root, corruption=corruption, severity=severity, transform=transform)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
        _, acc = evaluate(
            model,
            loader,
            criterion,
            device,
            desc=f"{corruption} severity {severity}"
        )
        corruption_scores.append(acc)
        all_scores.append(acc)
        results[corruption] = corruption_scores

    return results, float(np.mean(all_scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--option", choices=["A", "B"], default="A")
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--cifar10c-root", default="./CIFAR-10-C")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--save-path", default="best_model_augmix.pt")
    parser.add_argument("--eval-only", action="store_true")

    parser.add_argument("--use-augmix", action="store_true")
    parser.add_argument("--jsd-lambda", type=float, default=12.0)
    parser.add_argument("--augmix-severity", type=int, default=3)
    parser.add_argument("--augmix-width", type=int, default=3)
    parser.add_argument("--augmix-depth", type=int, default=-1)
    parser.add_argument("--augmix-alpha", type=float, default=1.0)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader, test_transform = create_dataloaders(
        args.data_root,
        args.option,
        args.batch_size,
        args.workers,
        args.use_augmix,
        args.augmix_severity,
        args.augmix_width,
        args.augmix_depth,
        args.augmix_alpha,
    )

    model = build_model(args.option, args.arch).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_acc = 0.0

    if not args.eval_only:
        for epoch in range(args.epochs):
            if args.use_augmix:
                train_loss, train_acc = train_one_epoch_augmix(
                    model, train_loader, criterion, optimizer, device, jsd_lambda=args.jsd_lambda
                )
            else:
                train_loss, train_acc = train_one_epoch_standard(
                    model, train_loader, criterion, optimizer, device
                )

            test_loss, test_acc = evaluate(model, test_loader, criterion, device, desc="Testing clean CIFAR-10")
            scheduler.step()

            print(
                f"Epoch [{epoch + 1}/{args.epochs}] | "
                f"train loss: {train_loss:.4f}, train acc: {train_acc:.2f}% | "
                f"clean test loss: {test_loss:.4f}, clean test acc: {test_acc:.2f}%"
            )

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(model.state_dict(), args.save_path)

        print(f"Best clean CIFAR-10 accuracy: {best_acc:.2f}%")
        model.load_state_dict(torch.load(args.save_path, map_location=device))
    else:
        model.load_state_dict(torch.load(args.save_path, map_location=device))

    clean_loss, clean_acc = evaluate(model, test_loader, criterion, device, desc="Final clean CIFAR-10 test")
    print(f"Final clean CIFAR-10 loss: {clean_loss:.4f}")
    print(f"Final clean CIFAR-10 accuracy: {clean_acc:.2f}%")

    if os.path.isdir(args.cifar10c_root):
        results, mean_c_acc = evaluate_cifar10c(
            model, args.cifar10c_root, test_transform, args.batch_size, args.workers, device, criterion
        )
        print("\nCIFAR-10-C results (accuracy by severity 1..5):")
        for corruption, scores in results.items():
            print(f"{corruption:20s}: {[round(s, 2) for s in scores]}")
        print(f"Mean CIFAR-10-C accuracy across all corruptions/severities: {mean_c_acc:.2f}%")
    else:
        print(
            f"\nSkipped CIFAR-10-C evaluation because '{args.cifar10c_root}' was not found. "
            "Download CIFAR-10-C and point --cifar10c-root to that folder."
        )


if __name__ == "__main__":
    main()
