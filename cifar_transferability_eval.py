
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision import models

from mobilenet import MobileNetV2

from sklearn.manifold import TSNE


CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR10_STD = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


# Models
def build_teacher(option: str, architecture: str = "resnet18") -> nn.Module:
    model = models.resnet18(weights=None)
    if option == "B":
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


def get_transform(option: str):
    image_size = 224 if option == "A" else 32
    return transforms.Compose([
        transforms.Resize((image_size, image_size)) if image_size != 32 else transforms.Lambda(lambda x: x),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010),
        ),
    ]), image_size


def denormalize(x: torch.Tensor, device: torch.device):
    return x * CIFAR10_STD.to(device) + CIFAR10_MEAN.to(device)


def renormalize(x: torch.Tensor, device: torch.device):
    return (x - CIFAR10_MEAN.to(device)) / CIFAR10_STD.to(device)


# PGD transfer attack
def pgd_linf_on_teacher(teacher, x, y, eps=4/255, alpha=1/255, steps=20, device=None):
    teacher.eval()
    x_nat = denormalize(x.detach(), device)
    delta = torch.empty_like(x_nat).uniform_(-eps, eps)
    x_adv_nat = torch.clamp(x_nat + delta, 0.0, 1.0)

    for _ in range(steps):
        x_adv_nat.requires_grad_(True)
        logits = teacher(renormalize(x_adv_nat, device))
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv_nat)[0]
        x_adv_nat = x_adv_nat.detach() + alpha * grad.sign()
        x_adv_nat = torch.max(torch.min(x_adv_nat, x_nat + eps), x_nat - eps)
        x_adv_nat = torch.clamp(x_adv_nat, 0.0, 1.0)

    return renormalize(x_adv_nat.detach(), device)


@torch.no_grad()
def clean_accuracy(model, loader, device, name):
    model.eval()
    total, correct = 0, 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
    acc = 100.0 * correct / total
    print(f"{name} clean accuracy: {acc:.2f}%")
    return acc


def transfer_accuracy(teacher, student, loader, device):
    teacher.eval()
    student.eval()
    total = 0
    student_correct = 0
    teacher_correct = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        adv = pgd_linf_on_teacher(teacher, images, labels, eps=4/255, alpha=1/255, steps=20, device=device)

        with torch.no_grad():
            teacher_preds = teacher(adv).argmax(dim=1)
            student_preds = student(adv).argmax(dim=1)

        total += labels.size(0)
        teacher_correct += (teacher_preds == labels).sum().item()
        student_correct += (student_preds == labels).sum().item()

    teacher_acc = 100.0 * teacher_correct / total
    student_acc = 100.0 * student_correct / total
    print(f"Teacher accuracy on teacher-crafted PGD-20 L_inf eps=4/255: {teacher_acc:.2f}%")
    print(f"Student accuracy on transferred PGD-20 L_inf eps=4/255: {student_acc:.2f}%")
    return teacher_acc, student_acc


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self.h1 = target_layer.register_forward_hook(self._forward_hook)
        self.h2 = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove(self):
        self.h1.remove()
        self.h2.remove()

    def __call__(self, x: torch.Tensor, class_idx: torch.Tensor):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        score.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return cam, logits


def tensor_to_numpy_image(x: torch.Tensor, device: torch.device):
    x = denormalize(x.unsqueeze(0), device)[0].detach().cpu().clamp(0, 1)
    return np.transpose(x.numpy(), (1, 2, 0))


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4):
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip((1 - alpha) * image + alpha * heat, 0, 1)


def save_student_gradcam_examples(teacher, student, loader, out_dir: Path, device, max_examples: int = 2):
    out_dir.mkdir(parents=True, exist_ok=True)
    gradcam = GradCAM(student, student.conv2)
    student.eval()
    teacher.eval()
    saved = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            clean_logits = student(images)
            clean_preds = clean_logits.argmax(dim=1)

        adv_images = pgd_linf_on_teacher(teacher, images, labels, eps=4/255, alpha=1/255, steps=20, device=device)

        with torch.no_grad():
            adv_logits = student(adv_images)
            adv_preds = adv_logits.argmax(dim=1)

        for i in range(images.size(0)):
            if clean_preds[i].item() == labels[i].item() and adv_preds[i].item() != labels[i].item():
                clean_cam, _ = gradcam(images[i:i+1], clean_preds[i:i+1])
                adv_cam, _ = gradcam(adv_images[i:i+1], adv_preds[i:i+1])

                clean_img = tensor_to_numpy_image(images[i], device)
                adv_img = tensor_to_numpy_image(adv_images[i], device)
                perturb = np.abs(adv_img - clean_img)
                perturb = perturb / (perturb.max() + 1e-8)

                fig, axes = plt.subplots(1, 4, figsize=(14, 4))
                axes[0].imshow(clean_img)
                axes[0].set_title(f"Clean\ntrue={CLASS_NAMES[labels[i].item()]}\npred={CLASS_NAMES[clean_preds[i].item()]}")
                axes[1].imshow(overlay_heatmap(clean_img, clean_cam[0, 0].detach().cpu().numpy()))
                axes[1].set_title("Student clean Grad-CAM")
                axes[2].imshow(overlay_heatmap(adv_img, adv_cam[0, 0].detach().cpu().numpy()))
                axes[2].set_title(f"Student transfer-attack Grad-CAM\npred={CLASS_NAMES[adv_preds[i].item()]}")
                axes[3].imshow(perturb)
                axes[3].set_title("|adv-clean|")
                for ax in axes:
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(out_dir / f"gradcam_example_{saved+1}.png", dpi=180, bbox_inches="tight")
                plt.close(fig)

                saved += 1
                if saved >= max_examples:
                    gradcam.remove()
                    return
    gradcam.remove()


# t-SNE on student features
@torch.no_grad()
def extract_student_features(student, x):
    out = F.relu(student.bn1(student.conv1(x)))
    out = student.layers(out)
    out = F.relu(student.bn2(student.conv2(out)))
    out = F.avg_pool2d(out, 4)
    out = out.view(out.size(0), -1)
    return out


def save_student_tsne_plot(teacher, student, loader, out_path: Path, device, max_points: int = 400):
    student.eval()
    teacher.eval()

    clean_feats = []
    adv_feats = []
    collected = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        adv_images = pgd_linf_on_teacher(teacher, images, labels, eps=4/255, alpha=1/255, steps=20, device=device)

        clean_feats.append(extract_student_features(student, images).cpu().numpy())
        adv_feats.append(extract_student_features(student, adv_images).cpu().numpy())

        collected += images.size(0)
        if collected >= max_points:
            break

    clean_feats = np.concatenate(clean_feats, axis=0)[:max_points]
    adv_feats = np.concatenate(adv_feats, axis=0)[:max_points]
    all_feats = np.concatenate([clean_feats, adv_feats], axis=0)

    emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(all_feats)

    n = len(clean_feats)
    plt.figure(figsize=(8, 6))
    plt.scatter(emb[:n, 0], emb[:n, 1], s=18, alpha=0.7, label="clean")
    plt.scatter(emb[n:, 0], emb[n:, 1], s=18, alpha=0.7, label="teacher-crafted adversarial")
    plt.legend()
    plt.title("Student feature t-SNE: clean vs transferred adversarial")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--teacher-option", choices=["A", "B"], default="B")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output-dir", default="./transfer_attack_outputs")
    parser.add_argument("--tsne-points", type=int, default=400)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform, _ = get_transform(args.teacher_option)
    test_dataset = torchvision.datasets.CIFAR10(
        root=args.data_root,
        train=False,
        download=True,
        transform=transform,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    teacher = build_teacher(args.teacher_option).to(device)
    teacher.load_state_dict(torch.load(args.teacher_checkpoint, map_location=device))
    teacher.eval()

    student = MobileNetV2(num_classes=10).to(device)
    student.load_state_dict(torch.load(args.student_checkpoint, map_location=device))
    student.eval()

    print("\nTransfer attack evaluation")
    print("-" * 40)
    teacher_clean = clean_accuracy(teacher, test_loader, device, "Teacher")
    student_clean = clean_accuracy(student, test_loader, device, "Student")
    teacher_adv, student_transfer = transfer_accuracy(teacher, student, test_loader, device)

    with open(out_dir / "transfer_results.txt", "w") as f:
        f.write(f"Teacher clean accuracy: {teacher_clean:.2f}%\n")
        f.write(f"Student clean accuracy: {student_clean:.2f}%\n")
        f.write(f"Teacher accuracy on teacher-crafted PGD-20 L_inf eps=4/255: {teacher_adv:.2f}%\n")
        f.write(f"Student accuracy on transferred PGD-20 L_inf eps=4/255: {student_transfer:.2f}%\n")

    print("\nSaving student Grad-CAM examples...")
    save_student_gradcam_examples(teacher, student, test_loader, out_dir / "student_gradcam_transfer", device, max_examples=2)

    print("Saving student t-SNE plot...")
    save_student_tsne_plot(teacher, student, test_loader, out_dir / "student_tsne_transfer.png", device, max_points=args.tsne_points)

    print(f"\nDone. Outputs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
