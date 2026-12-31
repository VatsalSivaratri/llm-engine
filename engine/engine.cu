#include <cstdio>
#include <iostream>
#include <fstream>
#include <unordered_map>
#include <string>
#include <filesystem>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define LOG(...) do { fprintf(stderr, "[engine] " __VA_ARGS__); fputc('\n', stderr); } while (0)
#define CHECK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        printf("line %d: %s\n", __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

struct Tensor {
  size_t offset;
  int rows;
  int cols;
};

const __half* tensor_ptr(const char* base, const Tensor &t) {
  return reinterpret_cast<const __half*> (base + t.offset);
}



__global__ embed(const __half* table, const int* tokens, float* out) {

}

/*
 * pseudocode:
 * 1. read manifest.txt from cpp to get all information about the data
 * 2. load the weights into memory
 * 3. pointer by name (whatever that means)
 * 4. Embedding kernel: read tokens.npy (int32). Give each token a block that copies row token_id of the table into an fp32 output of shape [ntok, 2048].
 * 5. Check it: copy the output back, write a raw .bin, and have Python compare it with embed.npy.
 */

std::unordered_map<std::string, Tensor> load_manifest(const std::string& path) {
  std::ifstream f(path);
  std::unordered_map<std::string, Tensor> map;
  if (!f.is_open()) {
    LOG("ERROR: Could not open %s", path.c_str());
    return std::unordered_map<std::string, Tensor> {};
  }
  std::string name; size_t offset; int rows; int cols; size_t crc;
  int no_lines = 0;
  while (f >> name >> offset >> rows >> cols >> crc) {
    Tensor t = {offset, rows, cols};
    map[name] = t;
    no_lines += 1;
  }

  LOG("Read %d lines", no_lines);

  return map;
}

int main(int argc, char** argv) {
  LOG("-- [STEP 1] Load manifest_txt --");
  std::string dir = argc > 1 ? argv[1] : "build";
  std::string manifest = dir + "/manifest.txt";
  std::string weights = dir + "/weights.bin";
  std::unordered_map<std::string, Tensor> manifest_map = load_manifest(manifest);
  LOG("manifest_map has %d items", manifest_map.size());
  LOG("-- [STEP 2] Load weights.bin --");
  std::uintmax_t weights_size = std::filesystem::file_size(weights);
  LOG("There are %ju bytes in weights.bin", weights_size);
  std::ifstream f(weights, std::ios::binary);
  std::vector<char> buf(weights_size);
  f.read(buf.data(), weights_size);
  if (!f) {
    LOG("[FAILURE]: Extracted: %zu", f.gcount());
  }
  LOG("Buffer size: %zu", buf.size());

  Tensor max_t{};
  for (const auto& [name, tensor] : manifest_map) {
    if (tensor.offset > max_t.offset) {
      max_t = tensor;
    }
  }
  size_t file_size = max_t.offset + ((size_t) max_t.rows *
                      (size_t) max_t.cols * 2);
  LOG("Calculated file size: %zu", file_size);

  LOG("-- [STEP 3] Copy Weights to CPU--");
  size_t free_before, free_after, total;
  CHECK(cudaMemGetInfo(&free_before, &total));
  LOG("[INFO] Before cudaMemcpy weights:\nFree memory - %zu \n"
      "Total memory - %zu", free_before >> 20, total >> 20);
  char* d_weights = nullptr;
  CHECK(cudaMalloc(&d_weights, buf.size()));
  CHECK(cudaMemcpy(d_weights, buf.data(), weights_size, cudaMemcpyHostToDevice));
  CHECK(cudaMemGetInfo(&free_after, &total));
  LOG("[INFO] After cudaMemcpy weights:\nFree memory - %zu \n"
      "Total memory - %zu", free_after >> 20, total >> 20);

}
