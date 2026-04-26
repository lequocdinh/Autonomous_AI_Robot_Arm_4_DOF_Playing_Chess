import torch
import cv2
import numpy as np
from ultralytics import YOLO

print("=" * 60)
print("TESTING YOLO ON GPU - FIXED VERSION")
print("=" * 60)

# 1. Verify PyTorch CUDA
print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
print(f"GPU Name: {torch.cuda.get_device_name(0)}")
print()

# 2. Load YOLO model và FORCE vào GPU
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# QUAN TRỌNG: Move model to GPU
model.to("cuda")  # Hoặc model.to(0)

# Verify model device
print(f"Model device BEFORE inference: {next(model.model.parameters()).device}")
print()

# 3. Create test image
test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

# 4. Run inference on GPU - Thêm device='cuda'
print("Running inference on GPU...")
results = model(test_img, device="cuda", verbose=False)  # FORCE GPU

print(f"Model device AFTER inference: {next(model.model.parameters()).device}")
print()

# 5. Show results
print("=" * 60)
print("INFERENCE RESULTS:")
print("=" * 60)
for r in results:
    print(f"Inference speed: {r.speed}")
    print(f"  - Preprocess: {r.speed['preprocess']:.2f}ms")
    print(f"  - Inference: {r.speed['inference']:.2f}ms (GPU)")
    print(f"  - Postprocess: {r.speed['postprocess']:.2f}ms")

# 6. Compare CPU vs GPU
print("\n" + "=" * 60)
print("CPU vs GPU COMPARISON:")
print("=" * 60)

# CPU inference
import time

start = time.time()
results_cpu = model(test_img, device="cpu", verbose=False)
cpu_time = (time.time() - start) * 1000
print(f"CPU inference: {cpu_time:.2f}ms")

# GPU inference
torch.cuda.synchronize()
start = time.time()
results_gpu = model(test_img, device="cuda", verbose=False)
torch.cuda.synchronize()
gpu_time = (time.time() - start) * 1000
print(f"GPU inference: {gpu_time:.2f}ms")

speedup = cpu_time / gpu_time
print(f"\n🚀 GPU Speedup: {speedup:.2f}x faster!")

if speedup > 2:
    print("✅ GPU IS WORKING CORRECTLY!")
else:
    print("⚠️  GPU might not be utilized properly")
