// Exact Goldilocks encoding for NVIDIA Pascal (sm_61), using CUDA 12.x.
#include "pascal_encode_device.h"
#include "pascal_field.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace pascal_encode_device {
namespace {
using Word = std::uint64_t;
using pascal_device::F;
constexpr unsigned THREADS = 256;

void checked(cudaError_t result, const char* operation) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string("Pascal encoding: ") + operation +
                             ": " + cudaGetErrorString(result));
}

// Higher transform layers have zero upper coefficients, so their butterflies
// simply repeat the initial coefficient block throughout the codeword.
__global__ void repeat_coefficients(Word* word, std::size_t n,
                                    std::size_t coefficient_count) {
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = coefficient_count +
                       static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += stride)
    word[i] = word[i & (coefficient_count - 1)];
}

__global__ void butterfly(Word* word, const Word* twiddles,
                          std::size_t n, unsigned layer) {
  const std::size_t half_block = std::size_t{1} << layer;
  const std::size_t twiddle_offset = n >> (layer + 1);
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n / 2; i += stride) {
    const std::size_t group = i >> layer;
    const std::size_t a = (group << (layer + 1)) + (i & (half_block - 1));
    const std::size_t b = a + half_block;
    const F u{word[a]};
    const F v = F{word[b]} * F{twiddles[twiddle_offset + group]};
    word[a] = (u + v).value;
    word[b] = (u - v).value;
  }
}

unsigned blocks(std::size_t work) {
  return static_cast<unsigned>(std::min<std::size_t>((work + THREADS - 1) / THREADS,
                                                    65535));
}

struct Workspace {
  int device = -1;
  Word* word = nullptr;
  Word* twiddles = nullptr;
  std::size_t word_bytes = 0;
  std::size_t twiddle_bytes = 0;
  cudaStream_t stream = nullptr;
  cudaEvent_t events[4] = {};

  ~Workspace() { release(); }

  void release() noexcept {
    if (device < 0) return;
    int previous = device;
    cudaGetDevice(&previous);
    if (previous != device) cudaSetDevice(device);
    if (stream) cudaStreamSynchronize(stream);
    if (word) cudaFree(word);
    if (twiddles) cudaFree(twiddles);
    for (auto& event : events) {
      if (event) cudaEventDestroy(event);
      event = nullptr;
    }
    if (stream) cudaStreamDestroy(stream);
    if (previous != device) cudaSetDevice(previous);
    device = -1;
    word = twiddles = nullptr;
    word_bytes = twiddle_bytes = 0;
    stream = nullptr;
  }

  void reserve(std::size_t bytes, bool timed) {
    int current;
    checked(cudaGetDevice(&current), "get CUDA device");
    if (current != device) {
      release();
      device = current;
    }
    if (!stream)
      checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");
    if (word_bytes < bytes) {
      if (word) checked(cudaFree(word), "release old codeword");
      word = nullptr;
      word_bytes = 0;
      checked(cudaMalloc(reinterpret_cast<void**>(&word), bytes), "allocate codeword");
      word_bytes = bytes;
    }
    if (twiddle_bytes < bytes) {
      if (twiddles) checked(cudaFree(twiddles), "release old twiddles");
      twiddles = nullptr;
      twiddle_bytes = 0;
      checked(cudaMalloc(reinterpret_cast<void**>(&twiddles), bytes), "allocate twiddles");
      twiddle_bytes = bytes;
    }
    if (timed)
      for (auto& event : events)
        if (!event) checked(cudaEventCreate(&event), "create timing event");
  }
};

double elapsed(cudaEvent_t first, cudaEvent_t last) {
  float milliseconds;
  checked(cudaEventElapsedTime(&milliseconds, first, last), "read elapsed GPU time");
  return milliseconds;
}
}  // namespace

void encode(unsigned log_n, unsigned log_dim, const Word* coefficients,
            const Word* twiddles, Word* output, Timing* timing) {
  if (timing) *timing = {};
  if (log_n >= std::numeric_limits<std::size_t>::digits - 3 || log_dim > log_n)
    throw std::runtime_error("Pascal encoding: invalid transform dimensions");
  if (!coefficients || !twiddles || !output)
    throw std::runtime_error("Pascal encoding: null host array");
  const std::size_t n = std::size_t{1} << log_n;
  const std::size_t coefficient_count = std::size_t{1} << log_dim;
  const std::size_t bytes = n * sizeof(Word);
  thread_local Workspace workspace;
  workspace.reserve(bytes, timing != nullptr);
  auto mark = [&](unsigned i) {
    if (timing) checked(cudaEventRecord(workspace.events[i], workspace.stream), "record timing event");
  };

  mark(0);
  checked(cudaMemcpyAsync(workspace.word, coefficients, coefficient_count * sizeof(Word),
                          cudaMemcpyHostToDevice, workspace.stream), "upload coefficients");
  checked(cudaMemcpyAsync(workspace.twiddles, twiddles, bytes,
                          cudaMemcpyHostToDevice, workspace.stream), "upload twiddles");
  mark(1);
  if (coefficient_count < n) {
    repeat_coefficients<<<blocks(n - coefficient_count), THREADS, 0, workspace.stream>>>(
        workspace.word, n, coefficient_count);
    checked(cudaGetLastError(), "launch coefficient repetition");
  }
  for (unsigned layer = log_dim; layer-- > 0;) {
    butterfly<<<blocks(n / 2), THREADS, 0, workspace.stream>>>(
        workspace.word, workspace.twiddles, n, layer);
    checked(cudaGetLastError(), "launch butterfly layer");
  }
  mark(2);
  checked(cudaMemcpyAsync(output, workspace.word, bytes, cudaMemcpyDeviceToHost,
                          workspace.stream), "download encoded word");
  mark(3);
  checked(cudaStreamSynchronize(workspace.stream), "complete encoding");
  if (timing) {
    timing->upload_ms = elapsed(workspace.events[0], workspace.events[1]);
    timing->kernel_ms = elapsed(workspace.events[1], workspace.events[2]);
    timing->download_ms = elapsed(workspace.events[2], workspace.events[3]);
  }
}
}  // namespace pascal_encode_device
