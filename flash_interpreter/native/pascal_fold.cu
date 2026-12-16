// No vendor CUDA headers or matrix instructions: CUDA 12.x, sm_61 compatible.
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "pascal_fold_device.h"

namespace pascal_device {
namespace {
constexpr unsigned THREADS = 128;
constexpr unsigned MAX_BLOCKS = 256;
constexpr std::size_t UPLOAD_WORDS = 1u << 20;

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::size_t multiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::invalid_argument("Pascal fold: dimensions overflow");
  return a * b;
}

std::size_t add(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::invalid_argument("Pascal fold: dimensions overflow");
  return a + b;
}

unsigned blocks(std::size_t count) {
  return static_cast<unsigned>(std::min<std::size_t>(
      (count - 1) / THREADS + 1, MAX_BLOCKS));
}

template <typename T> class Buffer {
public:
  Buffer() = default;
  explicit Buffer(std::size_t count) {
    if (count)
      check(cudaMalloc(&data_, multiply(count, sizeof(T))), "allocating Pascal fold buffer");
  }
  ~Buffer() { if (data_) cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : data_(std::exchange(other.data_, nullptr)) {}
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      if (data_) cudaFree(data_);
      data_ = std::exchange(other.data_, nullptr);
    }
    return *this;
  }
  T* data() const { return data_; }
private:
  T* data_ = nullptr;
};

__global__ void lift(const std::uint64_t* source, unsigned degree,
                     std::size_t count, E* target) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    E value = E::from(F{source[i * degree]});
    if (degree == 3) {
      value.c[1] = F{source[i * degree + 1]};
      value.c[2] = F{source[i * degree + 2]};
    }
    target[i] = value;
  }
}

__device__ void reduce(E (&parts)[THREADS][3], E q0, E q1, E q2, E* output) {
  unsigned tid = threadIdx.x;
  parts[tid][0] = q0;
  parts[tid][1] = q1;
  parts[tid][2] = q2;
  __syncthreads();
  for (unsigned step = THREADS / 2; step; step /= 2) {
    if (tid < step) {
      for (unsigned j = 0; j < 3; ++j)
        parts[tid][j] += parts[tid + step][j];
    }
    __syncthreads();
  }
  if (tid < 3) output[tid] = parts[0][tid];
}

__global__ void fold_round(const E* message, const E* coefficients,
                           std::size_t ell, std::size_t pairs, E* sums) {
  E q0 = E::zero(), q1 = E::zero(), q2 = E::zero();
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < pairs * ell; i += std::size_t(gridDim.x) * blockDim.x) {
    const std::size_t first = 2 * (i / ell) * ell + i % ell;
    const E c0 = coefficients[first], dc = coefficients[first + ell] - c0;
    const E m0 = message[first], dm = message[first + ell] - m0;
    q0 += c0 * m0;
    q1 += c0 * dm + dc * m0;
    q2 += dc * dm;
  }
  __shared__ E parts[THREADS][3];
  reduce(parts, q0, q1, q2, sums + 3 * blockIdx.x);
}

__global__ void round_total(const E* sums, unsigned count, E* output) {
  E q0 = E::zero(), q1 = E::zero(), q2 = E::zero();
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
    q0 += sums[3 * i];
    q1 += sums[3 * i + 1];
    q2 += sums[3 * i + 2];
  }
  __shared__ E parts[THREADS][3];
  reduce(parts, q0, q1, q2, output);
}

__global__ void fold_bind(const E* message, const E* coefficients, const E* tail,
                          E* next_message, E* next_coefficients, E* next_tail,
                          std::size_t ell, std::size_t r, std::size_t pairs,
                          E challenge) {
  const std::size_t main_count = pairs * ell;
  const std::size_t count = 2 * main_count + pairs * r;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    const E* source;
    E* target;
    std::size_t place, width;
    if (i < main_count) {
      source = message; target = next_message; place = i; width = ell;
    } else if (i < 2 * main_count) {
      source = coefficients; target = next_coefficients; place = i - main_count; width = ell;
    } else {
      source = tail; target = next_tail; place = i - 2 * main_count; width = r;
    }
    const std::size_t first = 2 * (place / width) * width + place % width;
    const E a = source[first];
    target[place] = a + challenge * (source[first + width] - a);
  }
}

class PascalFold final : public Fold {
public:
  PascalFold(unsigned row_bits, std::size_t ell, std::size_t r) : ell_(ell), r_(r) {
    if (row_bits >= std::numeric_limits<std::size_t>::digits || !ell || (ell & (ell - 1)))
      throw std::invalid_argument("Pascal fold: invalid row bits or message width");
    rows_ = std::size_t(1) << row_bits;
    capacity_[0] = rows_;
    capacity_[1] = rows_ / 2;
    const std::size_t width = add(multiply(2, ell), r);
    const std::size_t first_count = multiply(rows_, width);
    const std::size_t second_count = multiply(rows_ / 2, width);
    // Validate every allocation size before making the first allocation.
    multiply(first_count, sizeof(E));
    multiply(second_count, sizeof(E));
    storage_[0] = Buffer<E>(first_count);
    storage_[1] = Buffer<E>(second_count);
    sums_ = Buffer<E>(3 * MAX_BLOCKS + 3);
    check(cudaMemset(storage_[0].data(), 0, first_count * sizeof(E)), "zeroing Pascal fold rows");
  }

  void add_part(std::size_t first_row, unsigned degree, std::size_t real_rows,
                const std::uint64_t* host_message,
                const std::uint64_t* host_tail) override {
    if (started_ || finished_)
      throw std::logic_error("Pascal fold: cannot add rows after folding starts");
    if (degree != 1 && degree != 3)
      throw std::invalid_argument("Pascal fold: table degree must be one or three");
    if (real_rows > rows_)
      throw std::invalid_argument("Pascal fold: invalid number of real rows");
    std::size_t padded = 1;
    while (padded < real_rows) padded *= 2;
    if ((first_row & (padded - 1)) || first_row > rows_ - padded)
      throw std::invalid_argument("Pascal fold: part is unaligned or does not fit");
    for (const auto& range : parts_)
      if (first_row < range.second && range.first < first_row + padded)
        throw std::invalid_argument("Pascal fold: parts overlap");
    if (real_rows && (!host_message || (r_ && !host_tail)))
      throw std::invalid_argument("Pascal fold: null host table");
    if (real_rows)
      upload(host_message, degree, multiply(real_rows, ell_), message(0) + first_row * ell_);
    if (real_rows && r_)
      upload(host_tail, degree, multiply(real_rows, r_), tail(0) + first_row * r_);
    parts_.push_back({first_row, first_row + padded});
  }

  E* coefficients() override {
    if (started_ || finished_)
      throw std::logic_error("Pascal fold: coefficients must be populated before folding");
    return coefficient(side_);
  }

  std::array<E, 3> round() override {
    if (finished_ || rows_ < 2)
      throw std::logic_error("Pascal fold: no row variable remains");
    started_ = true;
    const unsigned grid = blocks(rows_ / 2 * ell_);
    fold_round<<<grid, THREADS>>>(message(side_), coefficient(side_), ell_, rows_ / 2, sums_.data());
    check(cudaGetLastError(), "reducing Pascal fold round");
    E* total = sums_.data() + 3 * MAX_BLOCKS;
    round_total<<<1, THREADS>>>(sums_.data(), grid, total);
    check(cudaGetLastError(), "totaling Pascal fold round");
    std::array<E, 3> result;
    check(cudaMemcpy(result.data(), total, 3 * sizeof(E), cudaMemcpyDeviceToHost),
          "reading Pascal fold round");
    return result;
  }

  void bind(const E& challenge) override {
    if (finished_ || rows_ < 2)
      throw std::logic_error("Pascal fold: no row variable remains");
    started_ = true;
    unsigned next = 1 - side_;
    const std::size_t pairs = rows_ / 2;
    const std::size_t count = pairs * (2 * ell_ + r_);
    fold_bind<<<blocks(count), THREADS>>>(
        message(side_), coefficient(side_), tail(side_),
        message(next), coefficient(next), tail(next), ell_, r_, pairs, challenge);
    check(cudaGetLastError(), "binding Pascal fold rows");
    side_ = next;
    rows_ = pairs;
  }

  void finish(E* host_message, E* host_tail, E* host_coefficients) override {
    if (finished_ || rows_ != 1)
      throw std::logic_error("Pascal fold: row variables remain or fold has ended");
    if (!host_message || (r_ && !host_tail))
      throw std::invalid_argument("Pascal fold: null final output");
    check(cudaMemcpy(host_message, message(side_), ell_ * sizeof(E), cudaMemcpyDeviceToHost),
          "reading Pascal folded message");
    if (r_)
      check(cudaMemcpy(host_tail, tail(side_), r_ * sizeof(E), cudaMemcpyDeviceToHost),
            "reading Pascal folded randomness");
    if (host_coefficients)
      check(cudaMemcpy(host_coefficients, coefficient(side_), ell_ * sizeof(E), cudaMemcpyDeviceToHost),
            "reading Pascal folded coefficients");
    finished_ = true;
  }

private:
  E* message(unsigned side) { return storage_[side].data(); }
  E* coefficient(unsigned side) { return storage_[side].data() + capacity_[side] * ell_; }
  E* tail(unsigned side) { return storage_[side].data() + 2 * capacity_[side] * ell_; }

  void upload(const std::uint64_t* host, unsigned degree, std::size_t count, E* device) {
    if (!staging_.data()) staging_ = Buffer<std::uint64_t>(UPLOAD_WORDS);
    const std::size_t step = UPLOAD_WORDS / degree;
    for (std::size_t offset = 0; offset < count; offset += step) {
      const std::size_t n = std::min(step, count - offset);
      check(cudaMemcpy(staging_.data(), host + offset * degree,
                       n * degree * sizeof(std::uint64_t), cudaMemcpyHostToDevice),
            "uploading Pascal fold table");
      lift<<<blocks(n), THREADS>>>(staging_.data(), degree, n, device + offset);
      check(cudaGetLastError(), "lifting Pascal fold table");
    }
  }

  std::size_t ell_, r_, rows_ = 0, capacity_[2] = {};
  unsigned side_ = 0;
  bool started_ = false, finished_ = false;
  Buffer<E> storage_[2], sums_;
  Buffer<std::uint64_t> staging_;
  std::vector<std::pair<std::size_t, std::size_t>> parts_;
};
}  // namespace

std::unique_ptr<Fold> make_fold(unsigned row_bits, std::size_t ell, std::size_t r) {
  return std::make_unique<PascalFold>(row_bits, ell, r);
}
}  // namespace pascal_device
