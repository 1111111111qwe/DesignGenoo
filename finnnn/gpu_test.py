import torch

# Check the basics
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}") # This should be 11.8

if torch.cuda.is_available():
    # Get GPU details
    gpu_id = 0
    gpu_name = torch.cuda.get_device_name(gpu_id)
    gpu_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1e9 # Convert to GB
    
    print(f"GPU device name: {gpu_name}") # Should print 'GeForce GTX 1050 Ti'
    print(f"GPU memory: {gpu_memory:.2f} GB") # Should print ~4.00 GB
    
    # Do a simple calculation on the GPU
    x = torch.tensor([1.0, 2.0, 3.0]).cuda()
    y = x * 2
    print(f"Tensor on device: {y.device}") # Should be 'cuda:0'
    print(f"Result: {y}")

else:
    print("!!! CPU is being used. Check your installation. !!!")