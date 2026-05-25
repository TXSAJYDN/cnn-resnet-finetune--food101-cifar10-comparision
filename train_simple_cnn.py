import argparse
import os
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from models.simple_cnn import SimpleCNN
from torch.utils.data import DataLoader, random_split, TensorDataset
from PIL import Image
from trainer import train_one_epoch, evaluate, _get_writer
@torch.no_grad()
def predict_files(model, files, classes, dataset, img_size, device, topk=5):
    try:
        import torchvision
        from torchvision import transforms
    except Exception:
        torchvision = None
        transforms = None
    if dataset.lower() == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        t = transforms.Compose([
            transforms.Resize(32),
            transforms.CenterCrop(32),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        t = transforms.Compose([
            transforms.Resize(img_size + 32),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
        ])
    model.eval()
    for fp in files:
        try:
            img = Image.open(fp).convert("RGB")
        except Exception:
            print(f"skip={fp}")
            continue
        x = t(img).unsqueeze(0).to(device)
        if device.type == "cuda":
            with torch.amp.autocast("cuda"):
                y = model(x)
        else:
            y = model(x)
        p = torch.softmax(y, dim=1)
        k = min(topk, p.size(1))
        vals, idxs = p.topk(k, dim=1)
        idxs = idxs[0].tolist()
        vals = vals[0].tolist()
        name = classes[idxs[0]] if 0 <= idxs[0] < len(classes) else str(idxs[0])
        print(f"image={fp} top1={name} prob={vals[0]:.4f}")
        s = []
        for i in range(k):
            ci = classes[idxs[i]] if 0 <= idxs[i] < len(classes) else str(idxs[i])
            s.append(f"{ci}:{vals[i]:.4f}")
        print(f"top{k}=" + ", ".join(s))
def build_dataloaders(args):
    try:
        import torchvision
        from torchvision import transforms
    except Exception:
        if args.dataset.lower() != "fake":
            raise RuntimeError("需要 torchvision 才能使用 CIFAR10 或 ImageFolder 数据集。请安装: conda install -c pytorch torchvision 或 pip install torchvision")
        torchvision = None
        transforms = None
    if args.dataset.lower() == "cifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        t_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        t_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        train_set = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, transform=t_train, download=True)
        val_set = torchvision.datasets.CIFAR10(root=args.data_dir, train=False, transform=t_val, download=True)
        num_classes = 10
    elif args.dataset.lower() == "imagefolder":
        size = args.img_size
        t_train = transforms.Compose([
            transforms.Resize(size + 32),
            transforms.CenterCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ])
        t_val = transforms.Compose([
            transforms.Resize(size + 32),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
        ])
        full = torchvision.datasets.ImageFolder(root=args.data_dir, transform=t_train)
        n_val = max(1, int(len(full) * args.val_split))
        n_train = len(full) - n_val
        train_set, val_set = random_split(full, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
        train_set.dataset.transform = t_train
        val_set.dataset.transform = t_val
        num_classes = len(full.classes)
    elif args.dataset.lower() == "fake":
        n = args.fake_size
        c = 3
        h = args.img_size
        w = args.img_size
        x = torch.rand(n, c, h, w)
        y = torch.randint(0, args.fake_classes, (n,))
        ds = TensorDataset(x, y)
        n_val = max(1, int(n * args.val_split))
        n_train = n - n_val
        train_set, val_set = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
        num_classes = args.fake_classes
    else:
        raise ValueError("dataset 仅支持: CIFAR10 | ImageFolder | Fake")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    return train_loader, val_loader, num_classes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="CIFAR10")
    parser.add_argument("--data-dir", type=str, default=str(Path("data")))
    parser.add_argument("--img-size", type=int, default=64)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--scheduler", type=str, default="step", choices=["step", "cosine"])
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--width-mult", type=float, default=1.0)
    parser.add_argument("--predict", type=str, default="")
    parser.add_argument("--predict-dir", type=str, default="")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--fake-size", type=int, default=1000)
    parser.add_argument("--fake-classes", type=int, default=10)
    parser.add_argument("--save-dir", type=str, default=str(Path("outputs")))
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, num_classes = build_dataloaders(args)
    model = SimpleCNN(num_classes=num_classes, width_mult=args.width_mult).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.scheduler == "step":
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.epochs // 3), gamma=0.5)
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    best_acc = 0.0
    os.makedirs(args.save_dir, exist_ok=True)
    start_epoch = 0
    writer = _get_writer(args.save_dir, "simple_cnn_cifar10")
    if args.test_only and not args.resume:
        default_best = os.path.join(args.save_dir, "best_model_simple_cnn.pt")
        if os.path.exists(default_best):
            args.resume = default_best
        else:
            legacy_best = os.path.join(args.save_dir, "best_model.pt")
            if os.path.exists(legacy_best):
                args.resume = legacy_best
    if args.resume:
        if os.path.exists(args.resume):
            ckpt = torch.load(args.resume, map_location=device)
        else:
            ckpt = torch.load(args.resume, map_location=device)
        state = ckpt.get("model_state") or ckpt.get("state_dict")
        if state is not None:
            model.load_state_dict(state, strict=False)
        if "optimizer_state" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception:
                pass
        if "scheduler_state" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            except Exception:
                pass
        start_epoch = ckpt.get("epoch", 0)
        best_acc = ckpt.get("best_acc", 0.0)
    if args.predict or args.predict_dir:
        if args.dataset.lower() == "cifar10":
            classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
        elif args.dataset.lower() == "imagefolder":
            try:
                import torchvision
                ds = torchvision.datasets.ImageFolder(root=args.data_dir)
                classes = ds.classes
            except Exception:
                classes = []
        else:
            classes = [str(i) for i in range(num_classes)]
        files = []
        if args.predict and os.path.isfile(args.predict):
            files.append(args.predict)
        if args.predict_dir and os.path.isdir(args.predict_dir):
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            for root, _, fnames in os.walk(args.predict_dir):
                for f in fnames:
                    if os.path.splitext(f.lower())[1] in exts:
                        files.append(os.path.join(root, f))
        if not files:
            print("no_valid_input")
            return
        predict_files(model, files, classes, args.dataset, args.img_size, device, topk=args.topk)
        return
    if args.test_only:
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"eval_only val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        return
    for epoch in range(1, args.epochs + 1):
        current_epoch = start_epoch + epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler if use_amp else None,
            epoch=current_epoch, writer=writer)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device,
                                     epoch=current_epoch, writer=writer)
        scheduler.step()
        print(f"epoch={current_epoch} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        ckpt_path = os.path.join(args.save_dir, "checkpoint_simple_cnn.pt")
        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": current_epoch,
            "best_acc": best_acc,
            "num_classes": num_classes,
        }, ckpt_path)
        if val_acc > best_acc:
            best_acc = val_acc
            best_path = os.path.join(args.save_dir, "best_model_simple_cnn.pt")
            torch.save({"model_state": model.state_dict(), "num_classes": num_classes}, best_path)
            print(f"saved={best_path} best_acc={best_acc:.4f}")
    final_path = os.path.join(args.save_dir, "last_model_simple_cnn.pt")
    torch.save({"model_state": model.state_dict(), "num_classes": num_classes}, final_path)
    print(f"saved={final_path} done")
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(str(e))
        sys.exit(1)
