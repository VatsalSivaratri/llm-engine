# llm-engine

An LLM inference engine for Llama-3.2-1B with my own CUDA kernels, measured against llama.cpp.

## Results (Tesla T4)

| What | Speed | % of measured limit | Date |
|---|---|---|---|
| Copy kernel, float (the measured limit) | 247.5 GB/s | 100% | Dec 25, 2026 |
| Copy kernel, float4 | 235.6 GB/s | 95% | Dec 25, 2026 |
| Matvec, one thread per row | 48 GB/s | 19% | Dec 25, 2026 |
| Matvec, one warp per row, 256 threads/block | 218-223 GB/s | 88-90% | Dec 25, 2026 |
| **llama.cpp F16, tg128 (number to chase)** | **95.6 tok/s** | ~95% | Dec 25, 2026 |

Matvec is 2048 x 8192, fp16 weights, fp32 sums. The T4's limit on paper is 320 GB/s.

## Run it

| Command | What it does |
|---|---|
| `make warp T=256` | Run the fast matvec with 256 threads per block, then check the answer |
| `make naive` | Same for the one-thread-per-row version |
| `make sweep` | Try every block size |
| `make test` | Check odd matrix shapes |
| `make copy` | Measure the GPU's real memory speed |
| `make sanitize` | Look for bad memory accesses |
| `make profile` | Profile with ncu (Colab, not Kaggle) |
| `./scripts/llama_baseline.sh` | Build llama.cpp and get its tokens per second |

## Where things are

| Folder | What's in it |
|---|---|
| `kernels/` | One `.cu` file per experiment |
| `scripts/` | Test data, answer checks, the llama.cpp baseline |
| `notebooks/` | A thin notebook that clones this repo and runs it |
