
import platform
import sys
import time

import torch
import torchvision

print("=" * 60)
print("CMP722 - Environment Check")
print("=" * 60)

print(f"Python version       : {sys.version.split()[0]}")
print(f"Operating system     : {platform.system()}")
print(f"OS version           : {platform.mac_ver()[0]}")
print(f"Architecture         : {platform.machine()}")
print(f"PyTorch version      : {torch.__version__}")
print(f"Torchvision version  : {torchvision.__version__}")

print("\nAccelerator Availability")
print("-" * 60)

print(f"CUDA available       : {torch.cuda.is_available()}")
print(f"MPS built            : {torch.backends.mps.is_built()}")
print(f"MPS available        : {torch.backends.mps.is_available()}")

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"Selected device      : {device}")

print("\nRunning tensor operation test...")

x = torch.randn(1024, 1024, device=device)
y = torch.randn(1024, 1024, device=device)

# Warm-up
_ = x @ y

if device.type == "mps":
    torch.mps.synchronize()
elif device.type == "cuda":
    torch.cuda.synchronize()

start_time = time.perf_counter()

z = x @ y

if device.type == "mps":
    torch.mps.synchronize()
elif device.type == "cuda":
    torch.cuda.synchronize()

elapsed = time.perf_counter() - start_time

print(f"Result shape         : {z.shape}")
print(f"Result device        : {z.device}")
print(f"Execution time       : {elapsed:.6f} seconds")
print(f"Finite values        : {torch.isfinite(z).all().item()}")

print("\nEnvironment check completed.")
print("=" * 60)
