"""
visualize.py  —  Grad-CAM 热力图 + 混淆矩阵 + Per-class Top-5 错误分析
用法示例：
  python visualize.py --arch resnet50 --dataset food101 --data-dir data
                      --ckpt outputs/best_resnet50_food101.pt
                      --mode gradcam --num-images 8
  python visualize.py --arch resnet50 --dataset food101 --data-dir data
                      --ckpt outputs/best_resnet50_food101.pt
                      --mode confusion
"""

import argparse
import os
import importlib
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np


# ─── Grad-CAM ────────────────────────────────────────────────────────────────

class GradCAM:
    """针对 ResNet/SimpleCNN 的通用 Grad-CAM 实现，无需第三方库。"""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self._feats = None
        self._grads = None
        self._fwd_hook = target_layer.register_forward_hook(self._save_feats)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_grads)

    def _save_feats(self, _, __, output):
        self._feats = output.detach()

    def _save_grads(self, _, __, grad_output):
        self._grads = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int = None):
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
        score = logits[0, class_idx]
        score.backward()

        weights = self._grads.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = (weights * self._feats).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = torch.clamp(cam, min=0)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam.squeeze().cpu().numpy(), class_idx

    def remove(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def _get_target_layer(model, arch: str):
    if arch.startswith("resnet"):
        return model.layer4[-1]
    # SimpleCNN: 最后一个 Conv 层
    convs = [m for m in model.features if isinstance(m, nn.Conv2d)]
    return convs[-1]


# ─── 数据集工具 ───────────────────────────────────────────────────────────────

def _make_val_loader(dataset: str, data_dir: str, batch_size: int = 64, workers: int = 2):
    import torchvision
    from torchvision import transforms

    if dataset == "food101":
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        t = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(), transforms.Normalize(mean, std),
        ])
        ds = torchvision.datasets.Food101(root=data_dir, split="test", transform=t, download=False)
    elif dataset == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, transform=t, download=False)
    else:
        raise ValueError(f"不支持的 dataset: {dataset}")

    loader = torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True
    )
    return loader, ds.classes


def _build_model(arch: str, num_classes: int, ckpt_path: str, device):
    if arch == "simple_cnn":
        from models.simple_cnn import SimpleCNN
        model = SimpleCNN(num_classes=num_classes).to(device)
    else:
        tvm = importlib.import_module("torchvision.models")
        model = getattr(tvm, arch)(weights=None).to(device)
        model.fc = nn.Linear(model.fc.in_features, num_classes).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state") or ckpt.get("state_dict")
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


# ─── 混淆矩阵 ─────────────────────────────────────────────────────────────────

def plot_confusion(loader, model, classes, device, out_dir: str, max_classes: int = 30):
    try:
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    except ImportError:
        print("需要 matplotlib 和 scikit-learn: pip install matplotlib scikit-learn")
        return

    all_preds, all_targets = [], []
    with torch.no_grad():
        for imgs, tgts in loader:
            imgs = imgs.to(device, non_blocking=True)
            preds = model(imgs).argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(tgts.tolist())

    cm = confusion_matrix(all_targets, all_preds)

    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    worst_idx = np.argsort(per_class_acc)[:10]
    print("\n=== Top-10 最差类别 ===")
    for idx in worst_idx:
        print(f"  {classes[idx]:30s}  acc={per_class_acc[idx]:.3f}")

    # 只展示前 max_classes 个类（避免 Food101 全部 101 类图太小）
    n = min(len(classes), max_classes)
    sub_cm = cm[:n, :n]
    fig, ax = plt.subplots(figsize=(max(10, n // 2), max(8, n // 2)))
    disp = ConfusionMatrixDisplay(confusion_matrix=sub_cm, display_labels=classes[:n])
    disp.plot(ax=ax, colorbar=True, xticks_rotation=45)
    ax.set_title(f"Confusion Matrix (first {n} classes)")
    plt.tight_layout()
    out_path = Path(out_dir) / "confusion_matrix.png"
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"saved={out_path}")

    # Per-class accuracy bar chart
    fig2, ax2 = plt.subplots(figsize=(max(12, len(classes) // 4), 4))
    ax2.bar(range(len(classes)), per_class_acc, color="#4e79a7")
    ax2.set_xlabel("class index")
    ax2.set_ylabel("accuracy")
    ax2.set_title("Per-class Accuracy")
    plt.tight_layout()
    out_path2 = Path(out_dir) / "per_class_accuracy.png"
    plt.savefig(out_path2, dpi=100)
    plt.close(fig2)
    print(f"saved={out_path2}")


# ─── Grad-CAM 可视化 ──────────────────────────────────────────────────────────

def plot_gradcam(loader, model, classes, device, arch: str, out_dir: str,
                 num_images: int = 8, denorm_mean=None, denorm_std=None):
    try:
        import matplotlib.pyplot as plt
        import matplotlib.cm as mpl_cm
        from PIL import Image as PILImage
    except ImportError:
        print("需要 matplotlib 和 Pillow")
        return

    target_layer = _get_target_layer(model, arch)
    gcam = GradCAM(model, target_layer)

    mean = np.array(denorm_mean or [0.485, 0.456, 0.406])
    std = np.array(denorm_std or [0.229, 0.224, 0.225])

    collected = 0
    fig, axes = plt.subplots(num_images, 2, figsize=(8, num_images * 3))
    if num_images == 1:
        axes = [axes]

    for imgs, tgts in loader:
        for j in range(imgs.size(0)):
            if collected >= num_images:
                break
            x = imgs[j:j+1].to(device)
            x.requires_grad_(True)
            cam, pred_idx = gcam(x)

            # 反归一化还原原图
            img_np = imgs[j].permute(1, 2, 0).numpy()
            img_np = np.clip(img_np * std + mean, 0, 1)

            # 叠加热力图
            import cv2
            h, w = img_np.shape[:2]
            cam_resized = cv2.resize(cam, (w, h))
            heatmap = mpl_cm.jet(cam_resized)[..., :3]
            overlay = np.clip(0.5 * img_np + 0.5 * heatmap, 0, 1)

            ax_orig, ax_cam = axes[collected]
            ax_orig.imshow(img_np)
            ax_orig.set_title(f"GT: {classes[tgts[j].item()]}", fontsize=8)
            ax_orig.axis("off")
            ax_cam.imshow(overlay)
            ax_cam.set_title(f"Pred: {classes[pred_idx]}", fontsize=8)
            ax_cam.axis("off")
            collected += 1
        if collected >= num_images:
            break

    gcam.remove()
    plt.tight_layout()
    out_path = Path(out_dir) / "gradcam.png"
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"saved={out_path}")


# ─── 主入口 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="resnet50",
                        choices=["resnet18", "resnet34", "resnet50", "simple_cnn"])
    parser.add_argument("--dataset", type=str, default="food101",
                        choices=["food101", "cifar10"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--save-dir", type=str, default="outputs")
    parser.add_argument("--mode", type=str, default="gradcam",
                        choices=["gradcam", "confusion", "all"])
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    loader, classes = _make_val_loader(args.dataset, args.data_dir,
                                        args.batch_size, args.workers)
    num_classes = len(classes)

    ckpt_path = args.ckpt
    if not ckpt_path:
        ckpt_path = os.path.join(args.save_dir, f"best_{args.arch}_{args.dataset}.pt")
    model = _build_model(args.arch, num_classes, ckpt_path, device)

    denorm = {
        "food101": {"denorm_mean": [0.485, 0.456, 0.406], "denorm_std": [0.229, 0.224, 0.225]},
        "cifar10": {"denorm_mean": [0.4914, 0.4822, 0.4465], "denorm_std": [0.2470, 0.2435, 0.2616]},
    }[args.dataset]

    if args.mode in ("gradcam", "all"):
        print("=== Grad-CAM ===")
        plot_gradcam(loader, model, classes, device, args.arch, args.save_dir,
                     num_images=args.num_images, **denorm)

    if args.mode in ("confusion", "all"):
        print("=== 混淆矩阵 ===")
        plot_confusion(loader, model, classes, device, args.save_dir)


if __name__ == "__main__":
    main()
