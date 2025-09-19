# check_gpu.py
import torch

# Check if CUDA (NVIDIA's GPU platform) is available to PyTorch
is_available = torch.cuda.is_available()
print(f"Is CUDA available? --- {is_available}")

if is_available:
    # Get the number of GPUs
    device_count = torch.cuda.device_count()
    print(f"Number of GPUs found: {device_count}")
    
    # Get the name of the current GPU
    current_device_name = torch.cuda.get_device_name(0)
    print(f"GPU Name: {current_device_name}")
else:
    print("PyTorch cannot find a CUDA-enabled GPU.")