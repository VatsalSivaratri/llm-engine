#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>

using namespace std;

#define INVALID_INPUT (-1)
#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        printf("line %d: %s\n", __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)


constexpr int WARPSIZE = 32;


/*
 * This program parallelizes the highly common matrix multiply operation
 * in C++.
 */

__global__ void mul(const __half* W, const __half* x, float* y, int row, 
                    int col) {
    int starting_column = threadIdx.x % warpSize;
    int warp_no = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    if (warp_no < row) {
        float sum = 0;
        for (int i = starting_column; i < col; i += warpSize) {
            sum += __half2float(W[warp_no * col + i]) * __half2float(x[i]);
        }
        sum += __shfl_down_sync(0xffffffff, sum, 16);
        sum += __shfl_down_sync(0xffffffff, sum, 8);
        sum += __shfl_down_sync(0xffffffff, sum, 4);
        sum += __shfl_down_sync(0xffffffff, sum, 2);
        sum += __shfl_down_sync(0xffffffff, sum, 1);
        if (!starting_column) {
            y[warp_no] = sum;
        }
    }
}


/*
 * 1. Run the kernel 5 times without timing it (warmup)
 * 2. 50 times: start event, launch, stop event, wait, save the ms
 * 3. Sort the 50 times, take the middle one
 * 4. Work out GB/s and print both numbers
 */

int main(int argc, char* argv[]) {
    if (argc < 2) {
        printf("usage: ./matvec_warp (threads_per_block)");
        return INVALID_INPUT;
    }
    vector<int> shape(2);
    FILE* f = fopen("shape.bin", "rb");
    fread(shape.data(), sizeof(int), shape.size(), f);
    fclose(f);
    int row = shape[0]; int col = shape[1];
    printf("%d %d\n", row, col);
    vector<__half> W(row * col); 
    vector<__half> x(col);
    vector<float> y(row);
    f = fopen("W.bin", "rb");
    fread(W.data(), sizeof(__half), W.size(), f);
    fclose(f);
    f = fopen("x.bin", "rb");
    fread(x.data(), sizeof(__half), x.size(), f);
    fclose(f);
    int w_bytes = row * col * sizeof(__half);
    int x_bytes = col * sizeof(__half);
    int y_bytes = row * sizeof(float);
    __half *dw; __half *dx; float *dy;
    CHECK(cudaMalloc(&dw, w_bytes));
    CHECK(cudaMalloc(&dx, x_bytes));
    CHECK(cudaMalloc(&dy, y_bytes));
    CHECK(cudaMemcpy(dw, W.data(), w_bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dx, x.data(), x_bytes, cudaMemcpyHostToDevice));
    int threadsPerBlock = atoi(argv[1]);
    int no_blocks = (row + (threadsPerBlock / WARPSIZE) - 1) / 
                    (threadsPerBlock / WARPSIZE);
    
    // warmup
    for (int i = 0; i < 1000; i++) {
        mul<<<no_blocks, threadsPerBlock>>> (dw, dx, dy, row, col);
        cudaDeviceSynchronize();
    }

    int no_trials = 50;
    vector<float> times(no_trials);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int i = 0; i < no_trials; i++) {
        cudaEventRecord(start);
        mul<<<no_blocks, threadsPerBlock>>> (dw, dx, dy, row, col);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        cudaEventElapsedTime(&(times[i]), start, stop);
    }
    sort(times.begin(), times.end());
    int median = no_trials / 2;
    double gb_total = (w_bytes + x_bytes) / 1e9;
    double seconds = times[median] / 1e3;
    double gbps = gb_total / seconds;
    printf("median time: %.2f ms\n", times[median]);
    printf("median usage: %.2f GB/s (%.1f%% of 320) \n", 
           gbps, (100 * gbps / 320));
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(y.data(), dy, y_bytes, cudaMemcpyDeviceToHost));

    f = fopen("y.bin", "wb");
    fwrite(y.data(), sizeof(float), y.size(), f);
    fclose(f);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
}
