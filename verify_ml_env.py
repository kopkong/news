import importlib
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".cache" / "matplotlib")
)

import torch


def version(package_name: str) -> str:
    module = importlib.import_module(package_name)
    return getattr(module, "__version__", "unknown")


print(f"torch: {torch.__version__}")
print(f"torch CUDA runtime: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA devices: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    x = torch.randn(2048, 2048, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print(f"test tensor device: {y.device}")
    print(f"test tensor mean: {float(y.mean().cpu()):.6f}")

for package_name in [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "transformers",
    "datasets",
    "accelerate",
]:
    print(f"{package_name}: {version(package_name)}")
