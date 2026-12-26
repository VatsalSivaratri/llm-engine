"""Write the 2048 x 8192 fp16 test matrix and vector to the current folder."""
import numpy as np

ROWS, COLS = 2048, 8192

rng = np.random.default_rng(0)  # fixed seed, so it's the same matrix every time
W = rng.standard_normal((ROWS, COLS)).astype(np.float16)
x = rng.standard_normal(COLS).astype(np.float16)

W.tofile("W.bin")
x.tofile("x.bin")
np.array(W.shape, dtype=np.int32).tofile("shape.bin")
print(f"wrote {ROWS} x {COLS}")
