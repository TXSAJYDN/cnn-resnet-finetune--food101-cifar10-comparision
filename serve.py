"""
serve.py  —  FastAPI 推理服务
支持 PyTorch checkpoint 和 ONNX Runtime 两种后端。

启动：
  uvicorn serve:app --host 0.0.0.0 --port 8000

接口：
  POST /predict          上传图片，返回 top-k 预测
  GET  /health           健康检查
  GET  /classes          返回所有类别名称
  GET  /docs             Swagger UI

配置（环境变量）：
  MODEL_ARCH     resnet18 | resnet50 | simple_cnn  (default: resnet50)
  MODEL_CKPT     checkpoint 路径                    (default: outputs/best_resnet50_food101.pt)
  ONNX_PATH      如果指定则使用 ONNX Runtime 后端
  DATASET        food101 | cifar10                  (default: food101)
  TOPK           返回前 k 个预测                    (default: 5)
"""

import io
import os
import time
import importlib
from typing import List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel

# ─── 配置 ────────────────────────────────────────────────────────────────────

ARCH = os.getenv("MODEL_ARCH", "resnet18")
# 自动寻找最佳的 checkpoint：如果存在蒸馏后的 ONNX，默认直接用 ONNX，无需设置环境变量
default_onnx = "outputs/resnet18_food101.onnx"
ONNX = os.getenv("ONNX_PATH", default_onnx if os.path.exists(default_onnx) else "")

# 如果不用 ONNX，自动决定 PyTorch ckpt 路径
if ONNX:
    CKPT = ""
else:
    CKPT = os.getenv("MODEL_CKPT", "outputs/best_resnet50_food101.pt")

DATASET = os.getenv("DATASET", "food101")
TOPK = int(os.getenv("TOPK", "5"))

FOOD101_CLASSES_N = 101
CIFAR10_CLASSES_N = 10
IMG_SIZE = {"food101": 224, "cifar10": 32}
MEAN = {"food101": [0.485, 0.456, 0.406], "cifar10": [0.4914, 0.4822, 0.4465]}
STD = {"food101": [0.229, 0.224, 0.225], "cifar10": [0.2470, 0.2435, 0.2616]}

# ─── 全局模型状态 ─────────────────────────────────────────────────────────────

_model = None
_ort_session = None
_classes: List[str] = []
_device = torch.device("cpu")


def _get_classes():
    if DATASET == "food101":
        try:
            import torchvision
            ds = torchvision.datasets.Food101(root="data", split="train", download=False)
            return ds.classes
        except Exception:
            return [str(i) for i in range(FOOD101_CLASSES_N)]
    elif DATASET == "cifar10":
        return ["airplane", "automobile", "bird", "cat", "deer",
                "dog", "frog", "horse", "ship", "truck"]
    return []


def _build_pt_model(arch, num_classes, ckpt_path, device):
    if arch == "simple_cnn":
        from models.simple_cnn import SimpleCNN
        m = SimpleCNN(num_classes=num_classes).to(device)
    else:
        tvm = importlib.import_module("torchvision.models")
        m = getattr(tvm, arch)(weights=None).to(device)
        m.fc = nn.Linear(m.fc.in_features, num_classes).to(device)
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        state = ck.get("model_state") or ck.get("state_dict")
        m.load_state_dict(state, strict=False)
    m.eval()
    return m


def _load_models():
    global _model, _ort_session, _classes, _device
    _classes = _get_classes()
    num_classes = len(_classes)
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if ONNX and os.path.exists(ONNX):
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] \
                if _device.type == "cuda" else ["CPUExecutionProvider"]
            _ort_session = ort.InferenceSession(ONNX, opts, providers=providers)
            print(f"[serve] ONNX backend loaded: {ONNX}")
        except Exception as e:
            print(f"[serve] ONNX load failed ({e}), falling back to PyTorch")

    if _ort_session is None:
        _model = _build_pt_model(ARCH, num_classes, CKPT, _device)
        print(f"[serve] PyTorch backend loaded: {CKPT}  device={_device}")


# ─── 图像预处理 ────────────────────────────────────────────────────────────────

def _preprocess(image_bytes: bytes) -> np.ndarray:
    from torchvision import transforms
    size = IMG_SIZE.get(DATASET, 224)
    mean = MEAN.get(DATASET, [0.485, 0.456, 0.406])
    std = STD.get(DATASET, [0.229, 0.224, 0.225])

    if DATASET == "food101":
        t = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        t = transforms.Compose([
            transforms.Resize(size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = t(img).unsqueeze(0)
    return tensor.numpy()


# ─── FastAPI App ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="Image Classifier API",
    description="ResNet / SimpleCNN 图像分类推理服务，支持 PyTorch 和 ONNX Runtime 后端",
    version="1.0.0",
)


@app.on_event("startup")
async def startup_event():
    _load_models()


class Prediction(BaseModel):
    rank: int
    class_name: str
    probability: float


class PredictResponse(BaseModel):
    top_k: List[Prediction]
    latency_ms: float
    backend: str


@app.get("/health")
async def health():
    return {"status": "ok", "backend": "onnx" if _ort_session else "pytorch",
            "dataset": DATASET, "num_classes": len(_classes)}


@app.get("/classes")
async def get_classes():
    return {"classes": _classes, "count": len(_classes)}


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...), topk: int = TOPK):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="请上传图片文件")

    image_bytes = await file.read()
    try:
        x_np = _preprocess(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"图片处理失败: {e}")

    t0 = time.perf_counter()
    if _ort_session is not None:
        in_name = _ort_session.get_inputs()[0].name
        logits = _ort_session.run(None, {in_name: x_np})[0]
        logits_t = torch.from_numpy(logits)
        backend = "onnx"
    else:
        with torch.no_grad():
            x_t = torch.from_numpy(x_np).to(_device)
            if _device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits_t = _model(x_t).cpu()
            else:
                logits_t = _model(x_t)
        backend = "pytorch"
    latency_ms = (time.perf_counter() - t0) * 1000

    probs = torch.softmax(logits_t, dim=1)[0]
    k = min(topk, len(_classes))
    vals, idxs = probs.topk(k)

    predictions = [
        Prediction(
            rank=r + 1,
            class_name=_classes[idx] if 0 <= idx < len(_classes) else str(idx),
            probability=round(float(v), 4),
        )
        for r, (v, idx) in enumerate(zip(vals.tolist(), idxs.tolist()))
    ]

    return PredictResponse(top_k=predictions, latency_ms=round(latency_ms, 2),
                            backend=backend)


@app.get("/", response_class=HTMLResponse)
async def index():
    html_content = """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>美食智能分类系统 | 毫秒级云端部署</title>
        <!-- Tailwind CSS & Font -->
        <script src="https://cdn.tailwindcss.com"></script>
        <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght=300;400;500;600;700&display=swap" rel="stylesheet">
        <!-- Lucide Icons -->
        <script src="https://unpkg.com/lucide@latest"></script>
        <style>
            body {
                font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
                background: linear-gradient(135deg, #fffbeb 0%, #fff1f2 100%); /* 温暖奶黄到马卡龙粉渐变 */
            }
            .glow-border:focus-within {
                border-color: #f43f5e;
                box-shadow: 0 0 15px rgba(244, 63, 94, 0.15);
            }
        </style>
    </head>
    <body class="text-slate-800 min-h-screen flex flex-col justify-between">
        
        <!-- Header -->
        <header class="border-b border-rose-100 bg-white/70 backdrop-blur sticky top-0 z-50 px-6 py-4 shadow-sm shadow-rose-100/10">
            <div class="max-w-6xl mx-auto flex items-center justify-between">
                <div class="flex items-center gap-3">
                    <div class="p-2 bg-gradient-to-tr from-rose-400 via-pink-400 to-amber-400 rounded-xl shadow-md shadow-rose-200">
                        <i data-lucide="chef-hat" class="w-6 h-6 text-white"></i>
                    </div>
                    <div>
                        <h1 class="font-bold text-lg tracking-tight bg-gradient-to-r from-rose-600 to-amber-600 bg-clip-text text-transparent">Food AI Recognition</h1>
                        <p class="text-[10px] text-rose-400/90 font-semibold tracking-wider uppercase">美味探寻 · 智能检测</p>
                    </div>
                </div>
                <div class="flex items-center gap-2">
                    <span id="backend-badge" class="px-3 py-1 text-xs font-semibold rounded-full bg-rose-50 text-rose-500 border border-rose-100 flex items-center gap-1.5">
                        <span class="w-1.5 h-1.5 rounded-full bg-rose-400 animate-ping"></span>
                        Loading...
                    </span>
                </div>
            </div>
        </header>

        <!-- Main Body -->
        <main class="max-w-6xl mx-auto px-6 py-12 flex-1 w-full grid grid-cols-1 md:grid-cols-12 gap-8 items-start">
            
            <!-- Left Panel: Uploader & Preview -->
            <div class="md:col-span-5 space-y-6">
                <div class="bg-white/95 border border-rose-100/50 rounded-2xl p-6 shadow-xl shadow-rose-200/20 backdrop-blur-sm">
                    <h2 class="font-bold text-lg text-slate-800 mb-4 flex items-center gap-2">
                        <i data-lucide="image-plus" class="w-5 h-5 text-rose-400"></i> 上传美食照片
                    </h2>
                    
                    <!-- Drag Area -->
                    <div id="drop-zone" class="border-2 border-dashed border-rose-100 hover:border-rose-400 hover:bg-rose-50/30 transition-all duration-300 rounded-xl p-8 text-center cursor-pointer group glow-border relative">
                        <input type="file" id="file-input" class="hidden" accept="image/*">
                        <div id="drop-prompt" class="space-y-4">
                            <div class="mx-auto w-12 h-12 rounded-full bg-rose-50/50 flex items-center justify-center group-hover:scale-110 transition-transform duration-300">
                                <i data-lucide="camera" class="w-6 h-6 text-rose-400"></i>
                            </div>
                            <div class="space-y-1">
                                <p class="text-sm font-semibold text-slate-700">点击拍照或拖拽照片到这里</p>
                                <p class="text-xs text-slate-400">支持各类美味佳肴 (JPG, PNG, WEBP)</p>
                            </div>
                        </div>
                        <img id="preview-img" class="hidden max-h-72 w-full object-cover rounded-lg shadow-md border border-rose-50" src="" alt="Preview">
                    </div>
                    
                    <button id="clear-btn" class="hidden w-full py-2.5 mt-4 border border-rose-100 hover:border-rose-400 text-rose-400 hover:text-rose-500 bg-rose-50/10 hover:bg-rose-50/30 rounded-xl text-sm font-semibold transition-all flex items-center justify-center gap-2">
                        <i data-lucide="refresh-cw" class="w-4 h-4"></i> 换一张图
                    </button>
                </div>
            </div>

            <!-- Right Panel: Results & Performance -->
            <div class="md:col-span-7 space-y-6">
                <!-- Perf Cards -->
                <div class="grid grid-cols-2 gap-4">
                    <div class="bg-white/95 border border-rose-100/50 rounded-2xl p-5 shadow-xl shadow-rose-200/20 backdrop-blur-sm">
                        <div class="text-xs font-semibold text-slate-400 mb-1 flex items-center gap-1.5">
                            <i data-lucide="clock" class="w-3.5 h-3.5 text-rose-400"></i> 推理时延 (Latency)
                        </div>
                        <div class="text-2xl font-black text-rose-500 tracking-tight" id="perf-latency">-- <span class="text-sm font-normal text-slate-400">ms</span></div>
                    </div>
                    <div class="bg-white/95 border border-rose-100/50 rounded-2xl p-5 shadow-xl shadow-rose-200/20 backdrop-blur-sm">
                        <div class="text-xs font-semibold text-slate-400 mb-1 flex items-center gap-1.5">
                            <i data-lucide="cpu" class="w-3.5 h-3.5 text-emerald-400"></i> 推理后端 (Backend)
                        </div>
                        <div class="text-2xl font-black uppercase text-emerald-500 tracking-tight" id="perf-backend">--</div>
                    </div>
                </div>

                <!-- Results Card -->
                <div class="bg-white/95 border border-rose-100/50 rounded-2xl p-6 shadow-xl shadow-rose-200/20 backdrop-blur-sm min-h-[295px] flex flex-col justify-between">
                    <div>
                        <h2 class="font-bold text-lg text-slate-800 mb-6 flex items-center gap-2">
                            <i data-lucide="cookie" class="w-5 h-5 text-rose-400"></i> 美食类别分析
                        </h2>
                        
                        <!-- Empty State -->
                        <div id="empty-results" class="flex flex-col items-center justify-center py-12 text-center">
                            <i data-lucide="utensils" class="w-12 h-12 text-rose-200 mb-3 animate-bounce"></i>
                            <p class="text-sm font-medium text-slate-400">识别后将为您绘制最可信的前 5 类佳肴</p>
                        </div>

                        <!-- Loading State -->
                        <div id="loading-results" class="hidden flex flex-col items-center justify-center py-12 text-center">
                            <svg class="animate-spin h-8 w-8 text-rose-500 mb-3" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                                <circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle>
                                <path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                            </svg>
                            <p class="text-sm font-medium text-rose-400">神经网络高速解析特征中...</p>
                        </div>

                        <!-- Data List -->
                        <div id="results-list" class="hidden space-y-4">
                            <!-- JS will inject results here -->
                        </div>
                    </div>
                </div>
            </div>
        </main>

        <!-- Footer -->
        <footer class="border-t border-rose-100 bg-white/50 px-6 py-4 text-center text-xs text-slate-400">
            <div class="max-w-6xl mx-auto flex flex-col sm:flex-row justify-between items-center gap-2">
                <div>Model Core: PyTorch (ResNet) / ONNX Runtime Optimized</div>
                <div class="flex gap-4">
                    <a href="/docs" target="_blank" class="hover:text-rose-500 font-medium transition-colors flex items-center gap-1"><i data-lucide="file-code" class="w-3.5 h-3.5"></i> API 文档</a>
                    <span class="text-rose-100">|</span>
                    <span>模型精度: 85.37% (ResNet18 蒸馏)</span>
                </div>
            </div>
        </footer>

        <!-- App Logic -->
        <script>
            // Initialize Lucide Icons
            lucide.createIcons();

            const dropZone = document.getElementById('drop-zone');
            const fileInput = document.getElementById('file-input');
            const dropPrompt = document.getElementById('drop-prompt');
            const previewImg = document.getElementById('preview-img');
            const clearBtn = document.getElementById('clear-btn');
            
            const emptyResults = document.getElementById('empty-results');
            const loadingResults = document.getElementById('loading-results');
            const resultsList = document.getElementById('results-list');
            
            const perfLatency = document.getElementById('perf-latency');
            const perfBackend = document.getElementById('perf-backend');
            const backendBadge = document.getElementById('backend-badge');

            // Fetch Health/Status
            async function checkStatus() {
                try {
                    const res = await fetch('/health');
                    const data = await res.json();
                    backendBadge.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-rose-400 animate-pulse"></span> ${data.backend.toUpperCase()} 后端就绪`;
                    backendBadge.className = "px-3 py-1 text-xs font-semibold rounded-full bg-rose-50 text-rose-500 border border-rose-100 flex items-center gap-1.5";
                } catch {
                    backendBadge.innerText = "服务不可用";
                    backendBadge.className = "px-3 py-1 text-xs font-semibold rounded-full bg-red-50 text-red-500 border border-red-100";
                }
            }
            checkStatus();

            // Setup Event Listeners
            dropZone.addEventListener('click', () => fileInput.click());
            
            dropZone.addEventListener('dragover', (e) => {
                e.preventDefault();
                dropZone.classList.add('border-rose-400', 'bg-rose-50/10');
            });

            dropZone.addEventListener('dragleave', () => {
                dropZone.classList.remove('border-rose-400', 'bg-rose-50/10');
            });

            dropZone.addEventListener('drop', (e) => {
                e.preventDefault();
                dropZone.classList.remove('border-rose-400', 'bg-rose-50/10');
                const file = e.dataTransfer.files[0];
                if (file && file.type.startsWith('image/')) {
                    handleFile(file);
                }
            });

            fileInput.addEventListener('change', (e) => {
                const file = e.target.files[0];
                if (file) handleFile(file);
            });

            clearBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                fileInput.value = '';
                previewImg.src = '';
                previewImg.classList.add('hidden');
                dropPrompt.classList.remove('hidden');
                clearBtn.classList.add('hidden');
                
                emptyResults.classList.remove('hidden');
                resultsList.classList.add('hidden');
                loadingResults.classList.add('hidden');
                
                perfLatency.innerHTML = '-- <span class="text-sm font-normal text-slate-400">ms</span>';
                perfBackend.innerText = '--';
            });

            // Process File Upload and Predict
            function handleFile(file) {
                const reader = new FileReader();
                reader.onload = (e) => {
                    previewImg.src = e.target.result;
                    previewImg.classList.remove('hidden');
                    dropPrompt.classList.add('hidden');
                    clearBtn.classList.remove('hidden');
                };
                reader.readAsDataURL(file);

                // Send to API
                predict(file);
            }

            async function predict(file) {
                emptyResults.classList.add('hidden');
                resultsList.classList.add('hidden');
                loadingResults.classList.remove('hidden');

                const formData = new FormData();
                formData.append('file', file);

                try {
                    const res = await fetch('/predict', {
                        method: 'POST',
                        body: formData
                    });
                    if (!res.ok) throw new Error('Inference error');
                    const data = await res.json();
                    
                    // Display Performance
                    perfLatency.innerHTML = `${data.latency_ms} <span class="text-sm font-normal text-slate-400">ms</span>`;
                    perfBackend.innerText = data.backend;
                    
                    // Render list
                    resultsList.innerHTML = '';
                    data.top_k.forEach(item => {
                        const pct = (item.probability * 100).toFixed(2);
                        const row = `
                            <div class="space-y-1">
                                <div class="flex justify-between text-sm">
                                    <span class="font-bold text-slate-700 capitalize">${item.rank}. ${item.class_name.replace(/_/g, ' ')}</span>
                                    <span class="text-rose-500 font-bold">${pct}%</span>
                                </div>
                                <div class="w-full bg-slate-100 rounded-full h-2">
                                    <div class="bg-gradient-to-r from-rose-400 via-pink-400 to-amber-400 h-2 rounded-full transition-all duration-500" style="width: ${pct}%"></div>
                                </div>
                            </div>
                        `;
                        resultsList.insertAdjacentHTML('beforeend', row);
                    });
                    
                    loadingResults.classList.add('hidden');
                    resultsList.classList.remove('hidden');

                } catch (err) {
                    loadingResults.classList.add('hidden');
                    emptyResults.classList.remove('hidden');
                    alert('推理请求失败：' + err.message);
                }
            }
        </script>
    </body>
    </html>
    """
    return html_content


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("serve:app", host="0.0.0.0", port=8000, reload=False)
