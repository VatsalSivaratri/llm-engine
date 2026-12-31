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

std::vector<int32_t> load_tokens(const std::string& path) {
  LOG("Loading tokens from %s", path.c_str());
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    LOG("ERROR: Could not open %s", path.c_str());
    return {};
  }
  uint16_t n_header_bytes;
  f.seekg(8, std::ios::cur);
  f.read(reinterpret_cast<char*>(&n_header_bytes), sizeof(n_header_bytes));
  f.seekg(n_header_bytes, std::ios::cur);
  LOG("There are %u bytes", n_header_bytes);
  int start = 8 + sizeof(uint16_t) + n_header_bytes;
  size_t count = (std::filesystem::file_size(path) - start) / sizeof(int32_t);
  std::vector<int32_t> ids(count);
  f.read(reinterpret_cast<char*>(ids.data()), count * sizeof(int32_t));
  if (!f) {
    LOG("ERROR: short read on %s", path.c_str()); return {};
  }
  LOG("Read in %zu token indices", count);
  return ids;
}


/*
 * Performt the RMSnorm operation with an input vector x, and weights w
 *
 * To recap:
 * rms = sqrt(x1^2 + x2^2 + x3^2 .. x{col-1}^2 / cols + eps)
 * out[i] = x[i] / rms * w[i % cols];
 */

__global__ void rmsnorm(const float* x, const __half* w, float* out) {
  __shared__ float partial[256];
  __shared__ float scale;
  // row = this block's row: blockIdx.x * 2048
  // A: sum x[row + c]^2 over this thread's columns (stride loop) into a local float
  // B: store it in partial[threadIdx.x]
  float running_sum = 0.0f;
  for (int c = threadIdx.x; c < 2048; c += blockDim.x) {
    running_sum += powf(x[blockIdx.x * 2048 + c], 2.0f);
  }
  partial[threadIdx.x] = running_sum;
  __syncthreads();
  // C: thread 0 only: add up all 256 partials,
  //    scale = 1.0f / sqrtf(total / 2048 + 1e-5f)
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int i = 0; i < 256; i++) {
      sum += partial[i];
    }
    scale = 1 / sqrtf(sum / 2048 + 1e-5f);
  }
  __syncthreads();
  // D: same stride loop: out = x * scale * __half2float(w[c])
  for (int c = threadIdx.x; c < 2048; c += blockDim.x) {
    out[blockIdx.x * 2048 + c] = x[blockIdx.x * 2048 + c] * scale * __half2float(w[c]);
  }
}


/*
 * Assign one block for each embedding.
 * For each thread, start at it's thread index, and then copy the
 * value from the table into the appropriate location in out.
 */
__global__ void embed(const __half* table, const int* tokens, float* out) {
  for (int c = threadIdx.x; c < 2048; c += blockDim.x) {
    out[blockIdx.x * 2048 + c] = __half2float(*(table + tokens[blockIdx.x] * 2048 + c));
  }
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
  LOG("manifest_map has %zu items", manifest_map.size());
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

  LOG("-- [STEP 4] Embedding lookup --");
  const __half* table = tensor_ptr(d_weights, manifest_map.at("model.embed_tokens.weight"));

  std::vector<int32_t> ids = load_tokens("dumps/france/tokens.npy");
  if (ids.empty()) return 1;
  int ntok = ids.size();
  for (int32_t id : ids) LOG("token id: %d", id);

  int32_t* d_ids = nullptr;
  CHECK(cudaMalloc(&d_ids, ntok * sizeof(int32_t)));
  CHECK(cudaMemcpy(d_ids, ids.data(), ntok * sizeof(int32_t), cudaMemcpyHostToDevice));

  float* d_out = nullptr;
  CHECK(cudaMalloc(&d_out, (size_t)ntok * 2048 * sizeof(float)));

  embed<<<ntok, 256>>>(table, d_ids, d_out);

  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  std::vector<float> out((size_t)ntok * 2048);
  CHECK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::ofstream o("build/embed_out.bin", std::ios::binary);
  o.write(reinterpret_cast<const char*>(out.data()), out.size() * sizeof(float));


  const __half* norm_w = tensor_ptr(d_weights, manifest_map.at("model.layers.0.input_layernorm.weight"));
  float* d_norm = nullptr;
  CHECK(cudaMalloc(&d_norm, (size_t)ntok * 2048 * sizeof(float)));
  rmsnorm<<<ntok, 256>>>(d_out, norm_w, d_norm);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());

  std::vector<float> norm((size_t)ntok * 2048);
  CHECK(cudaMemcpy(norm.data(), d_norm, norm.size() * sizeof(float), cudaMemcpyDeviceToHost));
  std::ofstream no("build/norm_out.bin", std::ios::binary);
  no.write(reinterpret_cast<const char*>(norm.data()), norm.size() * sizeof(float));
  no.close();
}
