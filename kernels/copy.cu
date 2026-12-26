#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>

#define BLOCK_WARP_THREADMISMATCH (-1)
#define COPY_FAILURE (-2)
#define INVALID_INPUT (-3)

using namespace std;

constexpr int WARPSIZE = 32;

#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        printf("line %d: %s\n", __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)


__global__ void copy_kernel(const float* src, float* dst, int n) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index < n) {
        dst[index] = src[index];   
    }
}

__global__ void copy_kernel4(const float4* src, float4* dst, int n) {
    int index = blockDim.x * blockIdx.x + threadIdx.x;
    if (index < n) {
        dst[index] = src[index];   
    }
}

int main(int argc, char* argv[]) {

    if (argc < 3) {
        printf("usage: ./copy 0 (float) or 1 (float4)\n");
        return INVALID_INPUT;
    }
    printf("Run %s\n", argv[2]);
    
    int n = 64 * 1024 * 1024;
    int no_threads = 256;
    int n4 = n / 4;
    int no_blocks4 = n4 / no_threads;

    bool use4 = atoi(argv[1]);

    if (use4) {
        printf("Using float4!\n");
    }
    else {
        printf("No float4!\n");
    }

    int no_blocks = (n / no_threads);
    if (no_threads % WARPSIZE) {
        return BLOCK_WARP_THREADMISMATCH;
    }

    vector<float> src(n);
    vector<float> dst(n);
    for (int i = 0; i < n; i++) {
        src[i] = i % 1000;
    }

    float* dsrc; float* ddst;
    cudaMalloc(&dsrc, n * sizeof(float));
    cudaMalloc(&ddst, n * sizeof(float));
    CHECK(cudaMemcpy(dsrc, src.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    int n_warmups = 1000;
    for (int i = 0; i < n_warmups; i++) {
        if (use4) {
            copy_kernel4<<<no_blocks4, no_threads>>>((float4*)dsrc, (float4*)ddst, n4);    
        }
        else {
            copy_kernel<<<no_blocks, no_threads>>>(dsrc, ddst, n);
        }
    }

    int n_trials = 50;
    vector<float> times(n_trials);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int i = 0; i < n_trials; i++) {
        CHECK(cudaEventRecord(start));
        if (use4) {
            copy_kernel4<<<no_blocks4, no_threads>>>((float4*)dsrc, (float4*)ddst, n4);    
        }
        else {
            copy_kernel<<<no_blocks, no_threads>>>(dsrc, ddst, n);
        }
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaEventElapsedTime(&(times[i]), start, stop));    
    }

    CHECK(cudaMemcpy(dst.data(), ddst, n * sizeof(float), cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; i++) {
        if (dst[i] != src[i]) {
            printf("WRONG!!!\n");
            return COPY_FAILURE;
        }
    }

    sort(times.begin(), times.end());
    int median = n_trials / 2;
    float median_time = times[median];
    float gbps = (2.0 * n * sizeof(float)) / (1e9 * (median_time / 1e3));
    printf("Median time in ms: %.3f\n", median_time);
    printf("GB/s: %.1f\n", gbps);
}
