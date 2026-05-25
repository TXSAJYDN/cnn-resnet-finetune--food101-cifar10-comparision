# ResNet Fine-tune & Knowledge Distillation

基于 PyTorch 的图像分类**端到端工程化管线**，覆盖从模型训练到生产部署的完整闭环：

- **迁移学习微调**：ResNet18 / ResNet50 在 Food101 / CIFAR10 上的 fine-tune
- **知识蒸馏**：Teacher (ResNet50) → Student (ResNet18)，精度提升 +2.32%
- **ONNX 导出与加速**：ONNX Runtime GPU 推理，延迟低至 **2 ms/张**，加速 5.5 倍
- **一键部署**：FastAPI + 前端 Web UI，上传即出结果，**体感零延迟**
- **可视化分析**：Grad-CAM 热力图、混淆矩阵、TensorBoard 训练曲线

> **核心亮点**：蒸馏后的 ResNet18 经 ONNX 导出后，推理延迟仅 **2.00 ms**（RTX 4060），上传食物照片后结果**瞬间返回**，完全无需等待，真正实现了"轻量高精度 + 极速部署"的工程化目标。

---

## 实验结果

### 模型精度对比

| Model | Dataset | Val Acc | Note |
|-------|---------|---------|------|
| ResNet50 (pretrained) | Food101 | **89.63%** | Teacher |
| ResNet18 (fine-tune only) | Food101 | 83.05% | baseline |
| ResNet18 (pretrained + distill) | Food101 | 84.75% | +1.70% vs baseline |
| ResNet18 (fine-tune + distill) | Food101 | **85.37%** | **+2.32% vs baseline** |
| SimpleCNN | CIFAR10 | 81.95% | — |

**结论：** 知识蒸馏在两种初始化条件下均有效提升 Student 性能。以微调后的 checkpoint 作为起点进行蒸馏效果最佳（+2.32%），验证了"好的初始化 + Teacher 软标签"的叠加收益。

### 推理性能对比 (GPU 测速)

基于 RTX 4060 显卡测试 200 次推理的平均延迟（batch_size=1）：

| 骨干模型 | 格式/引擎 | 文件大小 | 推理延迟 (Latency) | 加速比 | 部署角色 |
|---|---|---|---|---|---|
| **ResNet50** | PyTorch (`.pt`) | 95.0 MB | 11.06 ms/img | 1.00x (基准) | 高精度后端 |
| **ResNet50** | **ONNX-RT** (`.onnx`) | **95.0 MB** | **4.21 ms/img** | **2.63x** 🚀 | 生产后端首选 |
| **ResNet18** | PyTorch (`.pt`) | 45.1 MB | 4.41 ms/img | 2.50x | 轻量边缘端 |
| **ResNet18** | **ONNX-RT** (`.onnx`) | **45.1 MB** | **2.00 ms/img** | **5.53x** ⚡ (vs PT-50) | 极速边缘端首选 |

*注：知识蒸馏后的 ResNet18 (ONNX) 相比于原始 ResNet50 (PyTorch) 速度**提升 5.53 倍**，同时保留了 **85.37%** 的高精度（仅损失 4.26% 精度，换取 5.5 倍推理吞吐量）。*

---

## 快速开始

### 安装

```bash
pip install -r requirements.txt
```

### 训练

```bash
# ResNet50 fine-tune on Food101（推荐）
python fine-tune_resnet.py --arch resnet50 --pretrained --dataset food101 \
  --data-dir data --epochs 20 --batch-size 64 --amp \
  --scheduler cosine --warmup-epochs 2 --aug rand --label-smoothing 0.1

# SimpleCNN on CIFAR10
python train_simple_cnn.py --dataset cifar10 --epochs 30 --amp
```

### 知识蒸馏

```bash
# ImageNet 预训练 → 蒸馏（84.75%）
python distill.py \
  --teacher-ckpt outputs/best_resnet50_food101.pt \
  --dataset food101 --data-dir data \
  --epochs 20 --lr 5e-4 --temperature 4 --alpha 0.5 --amp

# 微调后 → 蒸馏（85.37%，最佳）
python distill.py \
  --teacher-ckpt outputs/best_resnet50_food101.pt \
  --student-ckpt outputs/best_resnet18_food101.pt \
  --dataset food101 --data-dir data \
  --epochs 20 --lr 1e-4 --temperature 4 --alpha 0.5 --amp
```

### ONNX 导出 & 速度对比

```bash
# 导出 Teacher (ResNet50) 并 benchmark
python export_onnx.py --arch resnet50 --dataset food101 \
  --ckpt outputs/best_resnet50_food101.pt --benchmark

# 导出 Student (ResNet18 蒸馏版) 并 benchmark
python export_onnx.py --arch resnet18 --dataset food101 \
  --ckpt outputs/best_distill_resnet18_food101.pt --benchmark
```

---

## Web 部署与在线推理

本项目内置了一个完整的 **FastAPI + 前端单页应用**，无需任何额外配置即可启动：

```bash
uvicorn serve:app --port 8000
```

启动后访问 **http://localhost:8000** 即可进入交互式美食识别页面。

### 设计特点

- **零配置启动**：服务会自动探测 `outputs/resnet18_food101.onnx`，存在则使用 ONNX Runtime 极速后端，否则自动降级为 PyTorch
- **拖拽上传**：支持点击选择或直接拖拽食物照片到上传区域
- **体感零延迟**：基于 ONNX Runtime GPU 加速，单张推理仅需 **2 ms**，上传后结果瞬间返回，完全不需要等待
- **实时性能监控**：页面右侧实时显示推理时延 (ms) 和当前后端引擎 (ONNX / PyTorch)
- **Top-5 可视化**：以渐变色进度条直观展示前 5 个最可能的食物类别及其置信度

### API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | Web 前端页面 |
| `POST` | `/predict` | 上传图片，返回 top-k 预测 + 延迟 |
| `GET` | `/health` | 服务状态（后端类型、类别数） |
| `GET` | `/classes` | 所有类别列表 |
| `GET` | `/docs` | Swagger UI 交互文档 |

---

## 可视化分析

```bash
# Grad-CAM 热力图
python visualize.py --arch resnet50 --dataset food101 \
  --ckpt outputs/best_resnet50_food101.pt --mode gradcam --num-images 8

# 混淆矩阵 + Per-class 精度
python visualize.py --arch resnet50 --dataset food101 \
  --ckpt outputs/best_resnet50_food101.pt --mode confusion

# TensorBoard 训练曲线
tensorboard --logdir outputs/runs
```

---

## 实验对比

```bash
python compare_experiments.py --data-dir data --plot
```

---

## 项目结构

```
├── fine-tune_resnet.py     ResNet 微调训练脚本
├── train_simple_cnn.py     SimpleCNN 基线训练
├── trainer.py              公共训练/评估工具（TensorBoard 集成）
├── distill.py              知识蒸馏脚本
├── export_onnx.py          ONNX 导出 + 速度 benchmark
├── serve.py                FastAPI 推理服务 + Web 前端
├── visualize.py            Grad-CAM + 混淆矩阵可视化
├── compare_experiments.py  多模型实验对比
├── requirements.txt        Python 依赖
├── models/
│   └── simple_cnn.py
├── outputs/                模型权重、ONNX 文件、图表、CSV
└── data/                   数据集（自动下载）
```

---

## 技术栈

**训练框架**：PyTorch · torchvision · AMP 混合精度
**推理引擎**：ONNX Runtime (GPU)
**Web 服务**：FastAPI · Uvicorn
**前端**：Tailwind CSS · Lucide Icons（内嵌于 serve.py，零额外依赖）
**可视化**：Matplotlib · TensorBoard · Grad-CAM
