"""
distill.py  —  知识蒸馏：ResNet50 (Teacher) → ResNet18 (Student)
支持 KD Loss = α * CE(student, labels) + (1-α) * KL(student_soft || teacher_soft)
用法：
  python distill.py --teacher-ckpt outputs/best_resnet50_food101.pt
                    --dataset food101 --data-dir data
                    --epochs 20 --lr 5e-4 --temperature 4 --alpha 0.5
                    --amp --save-dir outputs
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from trainer import evaluate, _get_writer


# ─── 蒸馏 Loss ────────────────────────────────────────────────────────────────

class DistillLoss(nn.Module):
    """
    KD Loss = α * CrossEntropy(logits, labels)
            + (1-α) * T^2 * KLDiv(log_softmax(logits/T), softmax(teacher/T))
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.5):
        super().__init__()
        self.T = temperature
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, labels):
        loss_ce = self.ce(student_logits, labels)
        soft_student = F.log_softmax(student_logits / self.T, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.T, dim=1)
        loss_kd = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (self.T ** 2)
        return self.alpha * loss_ce + (1.0 - self.alpha) * loss_kd


# ─── 训练一个 epoch（蒸馏版）─────────────────────────────────────────────────

def train_one_epoch_distill(student, teacher, loader, criterion, optimizer, device,
                             scaler=None, accumulate: int = 1,
                             epoch: int = 0, log_interval: int = 0, writer=None):
    student.train()
    teacher.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    total_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)

    for i, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.no_grad():
            teacher_logits = teacher(images)

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                student_logits = student(images)
                loss = criterion(student_logits, teacher_logits, targets) / accumulate
            scaler.scale(loss).backward()
            if (i + 1) % accumulate == 0 or (i + 1) == total_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            student_logits = student(images)
            loss = criterion(student_logits, teacher_logits, targets) / accumulate
            loss.backward()
            if (i + 1) % accumulate == 0 or (i + 1) == total_batches:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        loss_val = loss.detach().item() * accumulate
        total_loss += loss_val * images.size(0)
        _, preds = student_logits.max(1)
        total += targets.size(0)
        correct += preds.eq(targets).sum().item()

        if log_interval and ((i + 1) % log_interval == 0 or (i + 1) == total_batches):
            pct = (i + 1) * 100.0 / total_batches
            print(f"epoch={epoch} step={i+1}/{total_batches} ({pct:.1f}%) loss={loss_val:.4f}", flush=True)

    avg_loss = total_loss / total
    acc = correct / total

    if writer is not None:
        writer.add_scalar("Loss/train_distill", avg_loss, epoch)
        writer.add_scalar("Acc/train_distill", acc, epoch)

    return avg_loss, acc


# ─── 数据加载（复用 fine-tune_resnet.py 逻辑）────────────────────────────────

def _make_food101_loaders(data_dir: str, batch_size: int, workers: int):
    import torchvision
    from torchvision import transforms
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    t_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.25),
    ])
    t_val = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    train_ds = torchvision.datasets.Food101(root=data_dir, split="train", transform=t_train, download=True)
    val_ds = torchvision.datasets.Food101(root=data_dir, split="test", transform=t_val, download=True)
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=workers, pin_memory=True)
    return train_loader, val_loader, train_ds.classes


def _make_cifar10_loaders(data_dir: str, batch_size: int, workers: int):
    import torchvision
    from torchvision import transforms
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    t_train = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(), transforms.Normalize(mean, std),
    ])
    t_val = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    train_ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, transform=t_train, download=True)
    val_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, transform=t_val, download=False)
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=workers, pin_memory=True)
    return train_loader, val_loader, val_ds.classes


# ─── 主入口 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="知识蒸馏 Teacher→Student")
    parser.add_argument("--teacher-arch", type=str, default="resnet50")
    parser.add_argument("--student-arch", type=str, default="resnet18")
    parser.add_argument("--teacher-ckpt", type=str, default="")
    parser.add_argument("--student-ckpt", type=str, default="",
                        help="可选：学生预训练 checkpoint 作为初始化")
    parser.add_argument("--student-pretrained", action="store_true", default=True,
                        help="Student 使用 ImageNet 预训练权重初始化（默认开启）")
    parser.add_argument("--no-student-pretrained", dest="student_pretrained",
                        action="store_false", help="Student 从零开始训练")
    parser.add_argument("--dataset", type=str, default="food101",
                        choices=["food101", "cifar10"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--save-dir", type=str, default="outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=4.0,
                        help="蒸馏温度 T，越高软标签越平滑")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="CE loss 权重，1-alpha 为 KD loss 权重")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--accumulate-steps", type=int, default=1)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  T={args.temperature}  alpha={args.alpha}")

    # ── 数据 ──
    if args.dataset == "food101":
        train_loader, val_loader, classes = _make_food101_loaders(
            args.data_dir, args.batch_size, args.workers)
    else:
        train_loader, val_loader, classes = _make_cifar10_loaders(
            args.data_dir, args.batch_size, args.workers)
    num_classes = len(classes)

    # ── 模型 ──
    import torchvision.models as tvm

    def _build_resnet(arch, nc, ckpt_path, pretrained=False):
        wmap = {
            "resnet18": getattr(tvm, "ResNet18_Weights", None),
            "resnet34": getattr(tvm, "ResNet34_Weights", None),
            "resnet50": getattr(tvm, "ResNet50_Weights", None),
        }
        weights = None
        if pretrained and wmap.get(arch) is not None:
            weights = wmap[arch].DEFAULT
            print(f"{arch}: using ImageNet pretrained weights")
        m = getattr(tvm, arch)(weights=weights).to(device)
        m.fc = nn.Linear(m.fc.in_features, nc).to(device)
        if ckpt_path and os.path.exists(ckpt_path):
            ck = torch.load(ckpt_path, map_location=device)
            state = ck.get("model_state") or ck.get("state_dict")
            m.load_state_dict(state, strict=False)
            print(f"loaded {arch} from {ckpt_path}")
        return m

    teacher = _build_resnet(args.teacher_arch, num_classes, args.teacher_ckpt)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    teacher_ckpt_default = os.path.join(
        args.save_dir, f"best_{args.teacher_arch}_{args.dataset}.pt")
    if not args.teacher_ckpt and os.path.exists(teacher_ckpt_default):
        ck = torch.load(teacher_ckpt_default, map_location=device)
        state = ck.get("model_state") or ck.get("state_dict")
        teacher.load_state_dict(state, strict=False)
        print(f"auto-loaded teacher from {teacher_ckpt_default}")

    student = _build_resnet(args.student_arch, num_classes, args.student_ckpt,
                             pretrained=args.student_pretrained)

    # ── 优化器 / 损失 ──
    criterion = DistillLoss(temperature=args.temperature, alpha=args.alpha)
    ce_criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(student.parameters(), lr=args.lr,
                             weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    tag = f"distill_{args.student_arch}_{args.dataset}"
    os.makedirs(args.save_dir, exist_ok=True)
    writer = _get_writer(args.save_dir, tag)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch_distill(
            student, teacher, train_loader, criterion, optimizer, device,
            scaler=scaler, accumulate=max(1, args.accumulate_steps),
            epoch=epoch, log_interval=args.log_interval, writer=writer
        )
        val_loss, val_acc = evaluate(
            student, val_loader, ce_criterion, device, epoch=epoch, writer=writer
        )
        scheduler.step()
        print(f"epoch={epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
              f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        ckpt_path = os.path.join(args.save_dir, f"checkpoint_{tag}.pt")
        torch.save({"model_state": student.state_dict(), "epoch": epoch,
                    "best_acc": best_acc}, ckpt_path)

        if val_acc > best_acc:
            best_acc = val_acc
            best_path = os.path.join(args.save_dir, f"best_{tag}.pt")
            torch.save({"model_state": student.state_dict()}, best_path)
            print(f"saved={best_path} best_acc={best_acc:.4f}")

    final_path = os.path.join(args.save_dir, f"last_{tag}.pt")
    torch.save({"model_state": student.state_dict()}, final_path)
    print(f"saved={final_path} done")
    print(f"\n蒸馏完成！Student({args.student_arch}) best_val_acc={best_acc:.4f}")

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
