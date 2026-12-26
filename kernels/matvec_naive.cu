#include <cuda_fp16.h>
#include <cstdio>
#include <vector>
#include <algorithm>

using namespace std;
    
/*
 * The purpose of this program is to parallelize the highly common
 * matrix multiply operation in C++.
 */

__global__ void mul(const __half* W, const __half* x, float* y, int row, 
                    int col) {
    int thread_no = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (thread_no < row) {
        float m_sum = 0;
        for (int i = 0; i < col; i++) {
            m_sum +=  __half2float(W[thread_no * col + i]) * __half2float(x[i]);
        }
        *(y + thread_no) = m_sum;
    }
}


// 1. Run the kernel 5 times without timing it (warmup)
// 2. 50 times: start event, launch, stop event, wait, save the ms
// 3. Sort the 50 times, take the middle one
// 4. Work out GB/s and print both numbers

int main() {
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
    cudaMalloc(&dw, w_bytes);
    cudaMalloc(&dx, x_bytes);
    cudaMalloc(&dy, y_bytes);
    cudaMemcpy(dw, W.data(), w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x_bytes, cudaMemcpyHostToDevice);
    int threadsPerBlock = 32; // keep to a multiple of 32
    int no_blocks = (row + threadsPerBlock - 1) / threadsPerBlock;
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
    printf("synchronization error?: %s\n", 
           cudaGetErrorString(cudaGetLastError()));
    printf("copy back: %s", 
           cudaGetErrorString(cudaMemcpy(y.data(), dy, 
                                          y_bytes, cudaMemcpyDeviceToHost)));

    f = fopen("y.bin", "wb");
    fwrite(y.data(), sizeof(float), y.size(), f);
    fclose(f);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
}
