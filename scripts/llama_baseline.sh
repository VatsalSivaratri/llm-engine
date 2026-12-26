#!/bin/bash
# Build llama.cpp and measure the number to chase. The build is slow.
set -e
cd "$(dirname "$0")/.."
mkdir -p build && cd build

[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp

# Kaggle keeps the driver library where CMake doesn't look, so point to it.
LIB=$(find /usr /opt -name 'libcuda.so*' -not -path '*stub*' 2>/dev/null | head -1)
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
    ${LIB:+-DCUDA_cuda_driver_LIBRARY="$LIB"}
cmake --build llama.cpp/build --config Release --target llama-bench -j 4

MODEL=$(python3 -c 'from huggingface_hub import hf_hub_download as d; print(d("prithivMLmods/Llama-3.2-1B-GGUF", "Llama-3.2-1B.F16.gguf"))' | tail -1)

# One GPU only. Kaggle gives you two, and llama.cpp would use both.
CUDA_VISIBLE_DEVICES=0 ./llama.cpp/build/bin/llama-bench -m "$MODEL" -ngl 99 -n 128
