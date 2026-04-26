import torch
import torchvision
import torchaudio

print("=" * 55)
print(f"  PyTorch      : {torch.__version__}")
print(f"  TorchVision  : {torchvision.__version__}")
print(f"  TorchAudio   : {torchaudio.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
print(f"  CUDA version  : {torch.version.cuda}")
print(f"  cuDNN version : {torch.backends.cudnn.version()}")
print(f"  Device count  : {torch.cuda.device_count()}")

if torch.cuda.is_available():
    print(f"  Device name   : {torch.cuda.get_device_name(0)}")
    # GPU computation test
    x = torch.rand(1000, 1000, device='cuda')
    y = torch.rand(1000, 1000, device='cuda')
    z = torch.matmul(x, y)
    print(f"  GPU matmul    : OK (shape: {z.shape})")
    print(f"  Sample tensor : {torch.rand(3,3).cuda()}")
else:
    print("  ⚠️  CUDA is NOT available!")

import numpy
print(f"  NumPy version : {numpy.__version__}")
print("=" * 55)
