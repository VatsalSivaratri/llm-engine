#include <cstdio>
#include <cmath>
#include <vector>

using namespace std;

__global__ void vadd(const float* a, const float* b, float* c, int n) {
  int i = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

int main() {
  const int n = 1000000;
  const size_t bytes = n * sizeof(float);

  vector<float> a(n), b(n), c(n);
  for (int i = 0; i < n; i++) {
    a[i] = i * 0.5f;
    b[i] = i * 2.0f;
  }
  float *da, *db, *dc;
  cudaMalloc(&da, bytes);
  cudaMalloc(&db, bytes);
  cudaMalloc(&dc, bytes);

  // copy a and b to the GPU
  cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice);
  // copy(b.begin(), b.end(), db);
  //*da = a;
  //*db = b;

  int threads = 256;
  int blocks = (n + threads - 1) / threads; // 3907 * 256 >= n = 1,000,000
  vadd<<<blocks, threads>>>(da, db, dc, n);
  cudaDeviceSynchronize();
  printf("launch: %s\n", cudaGetErrorString(cudaGetLastError()));

  // copy result back
  printf("copy back: %s\n", cudaGetErrorString(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost)));
  //copy(dc, dc + n, c.begin());
  //c = *dc;

  int bad = 0;
  for(int i = 0; i < n; i++) {
    if (c[i] != a[i] + b[i]) {
      bad++;
    }
  }
  printf("number of bad additions: %d", bad);

  cudaFree(da); cudaFree(db); cudaFree(dc);
}
