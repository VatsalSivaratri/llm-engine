"""Compare y.bin with NumPy's answer. Exits with an error if it's wrong."""
import sys

import numpy as np

LIMIT = 1e-4

rows, cols = np.fromfile("shape.bin", dtype=np.int32)
W = np.fromfile("W.bin", dtype=np.float16).reshape(rows, cols)
x = np.fromfile("x.bin", dtype=np.float16)
y = np.fromfile("y.bin", dtype=np.float32)

ref = W.astype(np.float64) @ x.astype(np.float64)
error = np.abs(y - ref).max() / np.abs(ref).max()

ok = len(y) == rows and error < LIMIT
print("PASS" if ok else "FAIL", f"rows={len(y)} error={error:.3g}")
sys.exit(0 if ok else 1)
