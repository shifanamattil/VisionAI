import torch
import torchvision
import transformers
import streamlit

print("Environment verification")
print("------------------------")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Transformers:", transformers.__version__)
print("Streamlit:", streamlit.__version__)

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

print("------------------------")
print("Environment ready!")