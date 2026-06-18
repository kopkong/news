# 机器学习环境

本目录已经创建 Windows 虚拟环境：

```powershell
C:\Users\Admin\Documents\信息收集\.venv-ml
```

## 激活环境

```powershell
.\activate_ml.ps1
```

如果 PowerShell 阻止脚本运行，可以改用：

```powershell
.\.venv-ml\Scripts\Activate.ps1
```

## 启动 JupyterLab

```powershell
.\.venv-ml\Scripts\python.exe -m jupyter lab
```

## 验证 GPU

```powershell
.\.venv-ml\Scripts\python.exe .\verify_ml_env.py
```

当前已安装核心组件包括：

- PyTorch 2.11.0+cu128
- torchvision 0.26.0+cu128
- torchaudio 2.11.0+cu128
- JupyterLab
- pandas, scipy, scikit-learn
- matplotlib, seaborn
- transformers, datasets, accelerate, evaluate
- tensorboard, safetensors, sentencepiece

