#include <cuda_runtime.h>
#include <iostream>

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);   // 0 = first GPU

    std::cout << "name                  " << p.name << "\n"
              << "warp size             " << p.warpSize << "\n"
              << "max threads per block " << p.maxThreadsPerBlock << "\n"
              << "SMs                   " << p.multiProcessorCount << "\n"
              << "max threads per SM    " << p.maxThreadsPerMultiProcessor << "\n"
              << "registers per SM      " << p.regsPerMultiprocessor << "\n"
              << "L2 cache (bytes)      " << p.l2CacheSize << "\n"
              << "memory bus (bits)     " << p.memoryBusWidth << "\n";
}
