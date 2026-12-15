// Pascal uses the CUDA runtime and the portable Goldilocks field operations.
// EngineCpu owns the commitment oracle. These buffers hold sumcheck maps only.
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <vector>
#include "pascal_device.h"
#include "product_kernels.cuh"

namespace flash_pascal { void sync(); }

namespace pascal_device {
namespace {
constexpr unsigned THREADS = 128;
constexpr unsigned MAX_BLOCKS = 256;

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

unsigned blocks(size_t count) {
  return static_cast<unsigned>(std::min<size_t>((count + THREADS - 1) / THREADS, MAX_BLOCKS));
}

template <typename T> class Buffer {
public:
  explicit Buffer(size_t count) { check(cudaMalloc(&data_, count * sizeof(T)), "allocating CUDA buffer"); }
  ~Buffer() { cudaFree(data_); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  T *data() const { return data_; }
  void upload(const T *input, size_t count) {
    check(cudaMemcpy(data_, input, count * sizeof(T), cudaMemcpyHostToDevice), "uploading CUDA buffer");
  }
private:
  T *data_ = nullptr;
};

__global__ void equality_weights(const E *point, unsigned dimensions, E *weights, size_t count) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const E one = E::from(F{1});
    E weight = one;
    for (unsigned bit = 0; bit < dimensions; ++bit)
      weight = weight * (((i >> bit) & 1) ? point[bit] : one - point[bit]);
    weights[i] = weight;
  }
}

__global__ void fold_rows(const E *source, size_t width, E challenge, E *target) {
  const size_t half = width / 2;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < 3 * half; i += gridDim.x * blockDim.x) {
    const size_t offset = (i / half) * width + 2 * (i % half);
    target[i] = source[offset] + challenge * (source[offset + 1] - source[offset]);
  }
}

class PascalSumcheck final : public Product {
public:
  PascalSumcheck(const void *base_words, size_t width, const E *point, unsigned log_n)
      : width_(width), maps_{Buffer<E>(3 * width_), Buffer<E>(3 * width_ / 2)},
        weights_{Buffer<E>(width_ / 2), Buffer<E>(width_ / 4)}, sums_(3 * blocks(width_ / 2)) {
    const size_t count = 3 * width_;
    Buffer<F> witness(count);
    check(cudaMemcpy(witness.data(), base_words, count * sizeof(F), cudaMemcpyHostToDevice), "uploading witness");
    product_kernels::lift_maps<<<blocks(count), THREADS>>>(witness.data(), maps_[0].data(), count);
    check(cudaGetLastError(), "lifting witness to the extension field");
    // The first round sums over all Boolean variables to the right of bit zero.
    Buffer<E> remaining(log_n - 1);
    remaining.upload(point + 1, log_n - 1);
    equality_weights<<<blocks(width_ / 2), THREADS>>>(
        remaining.data(), log_n - 1, weights_[0].data(), width_ / 2);
    check(cudaGetLastError(), "building equality weights");
    flash_pascal::sync();
  }

  std::array<E, 3> round() override {
    if (width_ <= 1) throw std::logic_error("no variables remain in the Pascal sumcheck");
    unsigned grid = blocks(width_ / 2);
    product_kernels::product_round<THREADS><<<grid, THREADS>>>(
        maps_[side_].data(), weights_[side_].data(), width_, sums_.data());
    check(cudaGetLastError(), "reducing product residuals");
    std::vector<E> partial(3 * grid);
    check(cudaMemcpy(partial.data(), sums_.data(), partial.size() * sizeof(E), cudaMemcpyDeviceToHost),
          "reading block sums");
    std::array<E, 3> coefficients{};
    for (size_t i = 0; i < partial.size(); ++i) coefficients[i % 3] += partial[i];
    return coefficients;
  }

  void bind(const E &challenge) override {
    if (width_ <= 1) throw std::logic_error("no variables remain to fold");
    unsigned next = 1 - side_;
    fold_rows<<<blocks(3 * width_ / 2), THREADS>>>(maps_[side_].data(), width_, challenge, maps_[next].data());
    check(cudaGetLastError(), "folding product rows");
    if (width_ > 2) {
      product_kernels::marginalize<<<blocks(width_ / 4), THREADS>>>(
          weights_[side_].data(), weights_[next].data(), width_ / 4);
      check(cudaGetLastError(), "folding equality weights");
    }
    side_ = next;
    width_ /= 2;
  }

  std::array<E, 3> end_values() override {
    if (width_ != 1) throw std::logic_error("incomplete Pascal sumcheck");
    std::array<E, 3> result;
    check(cudaMemcpy(result.data(), maps_[side_].data(), 3 * sizeof(E), cudaMemcpyDeviceToHost),
          "reading final sumcheck evaluations");
    return result;
  }
private:
  size_t width_;
  unsigned side_ = 0;
  Buffer<E> maps_[2], weights_[2], sums_;
};
} // namespace

std::unique_ptr<Product> make_product(const void *base_words, size_t n, const E *point, unsigned log_n) {
  return std::make_unique<PascalSumcheck>(base_words, n, point, log_n);
}
} // namespace pascal_device

namespace flash_pascal {
using namespace pascal_device;

void initialize() {
  int device;
  check(cudaGetDevice(&device), "selecting CUDA device");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, device), "reading CUDA device properties");
  if (properties.major < 6 || (properties.major == 6 && properties.minor < 1))
    throw std::runtime_error("the Pascal sumcheck target needs compute capability 6.1 or newer");
  std::fprintf(stderr, "Pascal sumcheck GPU %s\n", properties.name);
}

void sync() { check(cudaDeviceSynchronize(), "synchronizing CUDA sumcheck"); }

void check_capacity(unsigned log_n) {
  size_t free_bytes, total_bytes;
  check(cudaMemGetInfo(&free_bytes, &total_bytes), "checking GPU memory");
  size_t n = size_t(1) << log_n;
  // Includes both map banks, equality weights, base witness, challenge and block sums.
  size_t needed = (21 * n / 4 + log_n + 3 * blocks(n / 2)) * sizeof(E) + 3 * n * sizeof(F);
  if (needed > free_bytes)
    throw std::runtime_error("not enough free GPU memory for the Pascal product sumcheck");
}

} // namespace flash_pascal
