from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch, zlib

path = hf_hub_download("meta-llama/llama-3.2-1b", "model.safe_tensors")
with safe_open(path, framework="pt") as f:
    names = sorted(f.keys())
    t = f.get_tensor(names[0])

data = t.to(torch.float16).numpy().tobytes()
