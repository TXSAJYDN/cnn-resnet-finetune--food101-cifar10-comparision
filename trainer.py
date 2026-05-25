"""
trainer.py  —  公共训练/评估工具，供 fine-tune_resnet.py 和 train_simple_cnn.py 共用。
支持：AMP、梯度累积、TensorBoard、最优 checkpoint 保存。
"""

import os
import torch
import torch.nn as nn


# ─── TensorBoard 懒加载 ──────────────────────────────────────────────────────

def _get_writer(log_dir: str, tag: str):
    """返回 SummaryWriter；若 tensorboard 未安装或创建失败则返回 None。"""
    try:
        from torch.utils.tensorboard import SummaryWriter
        run_dir = os.path.abspath(os.path.join(log_dir, "runs", tag))
        os.makedirs(run_dir, exist_ok=True)
        return SummaryWriter(log_dir=run_dir)
    except Exception:
        return None


# ─── 训练单 epoch ────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device,
                    scaler=None, accumulate_steps: int = 1,
                    epoch: int = 0, log_interval: int = 0,
                    writer=None):
    model.train()
    total_loss = 0.0
    total = 0
    correct = 0
    total_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)

    for i, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, targets) / accumulate_steps
            scaler.scale(loss).backward()
            if (i + 1) % accumulate_steps == 0 or (i + 1) == total_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            outputs = model(images)
            loss = criterion(outputs, targets) / accumulate_steps
            loss.backward()
            if (i + 1) % accumulate_steps == 0 or (i + 1) == total_batches:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        loss_val = loss.detach().item() * accumulate_steps
        total_loss += loss_val * images.size(0)
        _, preds = outputs.max(1)
        total += targets.size(0)
        correct += preds.eq(targets).sum().item()

        if log_interval and ((i + 1) % log_interval == 0 or (i + 1) == total_batches):
            pct = (i + 1) * 100.0 / total_batches
            print(f"epoch={epoch} step={i+1}/{total_batches} ({pct:.1f}%) loss={loss_val:.4f}", flush=True)

    avg_loss = total_loss / total
    acc = correct / total

    if writer is not None:
        try:
            writer.add_scalar("Loss/train", avg_loss, epoch)
            writer.add_scalar("Acc/train", acc, epoch)
        except Exception:
            pass

    return avg_loss, acc


# ─── 评估 ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, criterion, device, epoch: int = 0, writer=None):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, targets)
        total_loss += loss.detach().item() * images.size(0)
        _, preds = outputs.max(1)
        total += targets.size(0)
        correct += preds.eq(targets).sum().item()

    avg_loss = total_loss / total
    acc = correct / total

    if writer is not None:
        try:
            writer.add_scalar("Loss/val", avg_loss, epoch)
            writer.add_scalar("Acc/val", acc, epoch)
        except Exception:
            pass

    return avg_loss, acc


# ─── 通用训练循环 ─────────────────────────────────────────────────────────────

def run_training(
    model, train_loader, val_loader, criterion, optimizer, scheduler,
    device, args, tag: str, start_epoch: int = 0, best_acc: float = 0.0,
    freeze_epochs: int = 0
):
    """
    通用训练循环。
    - tag: 用于文件命名和 TensorBoard run 名称，如 'resnet18_food101'
    - freeze_epochs: 已经在外部完成的 freeze 阶段 epoch 数（用于偏移 epoch 编号）
    """
    use_amp = getattr(args, "amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    accumulate = max(1, getattr(args, "accumulate_steps", 1))
    log_interval = getattr(args, "log_interval", 0)
    save_dir = getattr(args, "save_dir", "outputs")
    epochs = args.epochs

    os.makedirs(save_dir, exist_ok=True)
    writer = _get_writer(save_dir, tag)

    if writer is not None:
        hparam_dict = {
            k: str(v) for k, v in vars(args).items()
            if isinstance(v, (int, float, str, bool))
        }
        writer.add_hparams(hparam_dict, {"hparam/placeholder": 0})

    for epoch in range(1, epochs + 1):
        current_epoch = start_epoch + freeze_epochs + epoch

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, accumulate_steps=accumulate,
            epoch=current_epoch, log_interval=log_interval, writer=writer
        )
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device,
            epoch=current_epoch, writer=writer
        )
        scheduler.step()

        print(
            f"epoch={current_epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f}"
            f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        ckpt_path = os.path.join(save_dir, f"checkpoint_{tag}.pt")
        torch.save({
            "model_state": model.state_dict(),
            "epoch": current_epoch,
            "best_acc": best_acc,
        }, ckpt_path)

        if val_acc > best_acc:
            best_acc = val_acc
            best_path = os.path.join(save_dir, f"best_{tag}.pt")
            torch.save({"model_state": model.state_dict()}, best_path)
            print(f"saved={best_path} best_acc={best_acc:.4f}")

    final_path = os.path.join(save_dir, f"last_{tag}.pt")
    torch.save({"model_state": model.state_dict()}, final_path)
    print(f"saved={final_path} done")

    if writer is not None:
        writer.close()

    return best_acc
