"""Run a matvec program on awkward shapes, in a temp folder.

usage: python3 scripts/test_shapes.py <program> [threads_per_block]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

SHAPES = [(2048, 8192), (2048, 33), (2048, 1), (2050, 64), (3, 64)]
LIMIT = 1e-4


def run(program, args, rows, cols):
    rng = np.random.default_rng(0)
    W = rng.normal(size=(rows, cols)).astype(np.float16)
    x = rng.normal(size=cols).astype(np.float16)
    with tempfile.TemporaryDirectory() as tmp:
        np.array(W.shape, dtype=np.int32).tofile(f"{tmp}/shape.bin")
        W.tofile(f"{tmp}/W.bin")
        x.tofile(f"{tmp}/x.bin")
        subprocess.run([program, *args], cwd=tmp, capture_output=True)
        if not os.path.exists(f"{tmp}/y.bin"):
            return False, "no output"
        y = np.fromfile(f"{tmp}/y.bin", dtype=np.float32)
    if len(y) != rows:
        return False, f"got {len(y)} rows"
    ref = W.astype(np.float64) @ x.astype(np.float64)
    error = np.abs(y - ref).max() / np.abs(ref).max()
    return error < LIMIT, f"error={error:.3g}"


program = os.path.abspath(sys.argv[1])
failed = 0
for rows, cols in SHAPES:
    ok, detail = run(program, sys.argv[2:], rows, cols)
    failed += not ok
    print("PASS" if ok else "FAIL", f"{rows} x {cols}", detail)
sys.exit(1 if failed else 0)
