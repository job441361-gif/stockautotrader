import torch
import time

print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("❌ CUDA NOT AVAILABLE")

device = torch.device("cuda")
print("Using device:", torch.cuda.get_device_name(0))

# Simple GPU stress test
x = torch.rand(10000, 10000, device=device)
t0 = time.time()
y = x @ x
torch.cuda.synchronize()
print("GPU matrix multiply time:", round(time.time() - t0, 3), "seconds")
print("✅ GPU test passed")
