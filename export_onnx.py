"""
export_onnx.py  —  把 PyTorch checkpoint 导出为 ONNX，并对比推理速度
用法：
  python export_onnx.py --arch resnet50 --dataset food101
                        --ckpt outputs/best_resnet50_food101.pt
                        --out outputs/resnet50_food101.onnx
                        --benchmark
"""

import argparse
import os
import time
import importlib

import torch
import torch.nn as nn
import numpy as np


FOOD101_CLASSES_N = 101
CIFAR10_CLASSES_N = 10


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


def export_onnx(model, out_path: str, img_size: int, opset: int = 17):
    dummy = torch.randn(1, 3, img_size, img_size)
    # 强制将模型移到 CPU 导出以防 legacy 导出器出错，且使用旧版经典导出器（通过指定非 dynamo 选项）
    # 在 PyTorch 2.0+ 中通过 export_params=True 确保权重合并在单个 onnx 文件中
    torch.onnx.export(
        model.cpu(), dummy, out_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
        export_params=True,
    )
    
    # 统计主文件及其外置数据（如果有）的真实大小
    size_bytes = os.path.getsize(out_path)
    data_path = out_path + ".data"
    if os.path.exists(data_path):
        size_bytes += os.path.getsize(data_path)
    size_mb = size_bytes / 1e6
    print(f"ONNX saved → {out_path}  ({size_mb:.1f} MB)")


def benchmark(model_pt, onnx_path: str, img_size: int, n_runs: int = 200,
              device_pt=None):
    import onnxruntime as ort

    dummy_np = np.random.randn(1, 3, img_size, img_size).astype(np.float32)
    dummy_pt = torch.from_numpy(dummy_np)
    if device_pt is not None:
        dummy_pt = dummy_pt.to(device_pt)
        model_pt = model_pt.to(device_pt)

    # PyTorch warmup
    with torch.no_grad():
        for _ in range(10):
            model_pt(dummy_pt)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model_pt(dummy_pt)
    pt_ms = (time.perf_counter() - t0) / n_runs * 1000

    # ONNX Runtime
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
        if device_pt and device_pt.type == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(onnx_path, sess_options, providers=providers)
    in_name = sess.get_inputs()[0].name
    for _ in range(10):
        sess.run(None, {in_name: dummy_np})
    t1 = time.perf_counter()
    for _ in range(n_runs):
        sess.run(None, {in_name: dummy_np})
    ort_ms = (time.perf_counter() - t1) / n_runs * 1000

    print(f"\n=== Benchmark ({n_runs} runs, batch=1) ===")
    print(f"  PyTorch  : {pt_ms:.2f} ms/img")
    print(f"  ONNX-RT  : {ort_ms:.2f} ms/img")
    print(f"  Speedup  : {pt_ms / ort_ms:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="resnet50",
                        choices=["resnet18", "resnet34", "resnet50", "simple_cnn"])
    parser.add_argument("--dataset", type=str, default="food101",
                        choices=["food101", "cifar10"])
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--img-size", type=int, default=0,
                        help="0 = 自动推断 (food101→224, cifar10→32)")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--save-dir", type=str, default="outputs")
    args = parser.parse_args()

    num_classes = FOOD101_CLASSES_N if args.dataset == "food101" else CIFAR10_CLASSES_N
    img_size = args.img_size or (224 if args.dataset == "food101" else 32)

    ckpt_path = args.ckpt or os.path.join(
        args.save_dir, f"best_{args.arch}_{args.dataset}.pt")
    out_path = args.out or os.path.join(
        args.save_dir, f"{args.arch}_{args.dataset}.onnx")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(args.arch, num_classes, ckpt_path, device)

    export_onnx(model, out_path, img_size, opset=args.opset)

    if args.benchmark:
        try:
            benchmark(model, out_path, img_size, device_pt=device)
        except ImportError:
            print("安装 onnxruntime 以运行 benchmark: pip install onnxruntime")


if __name__ == "__main__":
    main()
