from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch, zlib
import logging
import numpy as np

logging.basicConfig(
    level = logging.DEBUG,
    format="%(asctime)s [%(levelname)s] (Line %(lineno)d): %(message)s",
    datefmt="%H:%M:%S"
)

path = hf_hub_download("meta-llama/Llama-3.2-1B", "model.safetensors")
offset = 0
with (safe_open(path, framework="pt") as f,
    open("build/weights.bin", "wb") as w,
    open("build/manifest.txt", "w") as m):
    names = sorted(f.keys())
    for i in range(len(names)):
        t = f.get_tensor(names[i])
        shape = tuple(t.shape)
        logging.info("%d %s %s", i + 1, names[i], shape)
        half = t.to(torch.float16)
        assert not torch.isinf(half).any(), f"{names[i]} doesn't fit in fp16"
        data = half.numpy().tobytes()
        w.write(data)
        crc = zlib.crc32(data)
        rows, cols = shape if len(shape) == 2 else (1, shape[0])
        m.write(f"{names[i]} {offset} {rows} {cols} {crc}\n")
        offset += len(data)
for line in open("build/manifest.txt"):
    name, offset, rows, cols, crc = line.split()
    chunk = np.fromfile("build/weights.bin", dtype=np.float16,
                        count=int(rows) * int(cols), offset=int(offset))
    assert zlib.crc32(chunk.tobytes()) == int(crc), f"{name} doesn't match"
print("PASS")
