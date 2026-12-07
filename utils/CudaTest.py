import torch
import os

import torch.version

if os.system('nvcc -V'):
    print('未检测到CUDA , 请先安装 CUDA')

# 检查设备版本
print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)
print("Is CUDA available:", torch.cuda.is_available())
print("Device count:", torch.cuda.device_count())
print("Current device:", torch.cuda.current_device())
print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))