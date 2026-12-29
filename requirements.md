# 环境与依赖说明

## 实测环境

- Windows 11，16 GB 内存，13th Gen Intel Core i7-13700H
- NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存，NVIDIA 驱动 566.24
- Python 3.10.4（独立虚拟环境）
- PyTorch 2.2.2+cu121、torchvision 0.17.2+cu121、CUDA 12.1
- Ultralytics 8.3.202、NumPy 1.26.4、OpenCV 4.11.0.86

## 安装步骤

在 Windows PowerShell 中，从 `digitRecognition` 目录开始：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
# cu121 index 提供与本机 GPU 驱动匹配的 Windows 轮子
.\.venv\Scripts\python.exe -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 仅数据标注需要；不影响训练和评估依赖
.\.venv\Scripts\python.exe -m pip install labelImg==1.8.6
```

> 注意：本仓库上游注释写的是 PyTorch 2.2.2 + CUDA 12.1；NumPy 必须使用
> `<2`（实测 1.26.4），否则该版本 PyTorch 的二进制模块无法导入。OpenCV 也
> 固定为 4.11.0.86。直接安装未固定版本时 pip 会选 NumPy 2.x / OpenCV 5.x
> 并出现 ABI 警告，因此这里固定了已验证的版本。

## 运行入口

```powershell
# 1) 从数据仓库重建固定种子的训练/留出清单（两个仓库为兄弟目录）
python scripts/make_splits.py
# 2) 基线 40 轮
python train_baseline.py
# 3) 从基线最佳权重两阶段微调 30 轮，结果写入 runs/train/YOLOv5
python train.py
# 4) 仅在全部训练结束后，用干净测试集评估
python val.py --weights runs/train/YOLOv5/weights/best.pt --name final
# 5) 推理并保存可视化图片
python detect.py
```

本机曾因工作区对默认用户配置目录没有写权限而使用以下环境变量；若默认目录
可写则可不设置：

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path ..\).Path + '\.ultralytics'
$env:MPLCONFIGDIR = (Resolve-Path ..\).Path + '\.matplotlib'
```

说明：`configs/data_num1to6.yaml` 是训练/留出配置；本仓库的 Ultralytics
副本把训练时验证集键写作 `test`，所以该文件把 `test` 明确指向训练集内留出
的 `images/val`。`configs/data_num1to6_test.yaml` 才指向最终干净测试集，
仅用于最后 `val.py` 评估。训练/调参阶段未使用最终测试集。
