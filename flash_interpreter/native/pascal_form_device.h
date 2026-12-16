// Structured coefficient forms for CUDA 12.x / NVIDIA Pascal. No vendor headers.
#pragma once
#include "pascal_field.h"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pascal_form_device {
using E = pascal_device::E;
struct Timing { double upload_ms = 0, kernel_ms = 0, download_ms = 0; };

// Packed host Table storage: (row * length + column) * degree + coordinate.
// Logical entry j has row j mod 2^log_rows; omitted rows are zero. A contiguous
// E vector is represented by rows=1, length=size, log_rows=0, degree=3.
struct DenseView {
  const std::uint64_t* data = nullptr;
  std::size_t rows = 0, length = 0;
  unsigned log_rows = 0, degree = 1;
};
struct Tensor {
  E scalar = E::from({1});
  std::uint64_t choice_mask = 0, choice_value = 0;
  std::vector<E> pairs;  // (lo,hi), non-choice variables only, low bit first
  std::vector<unsigned> dense_vars;
  DenseView dense;
  std::size_t first = 0;
  bool has_dense = false;
};
struct Entry { std::uint64_t index = 0; E coefficient = {}; };
struct EngineTerm {
  E scale = E::from({1});
  std::uint64_t choice_mask = 0, choice_value = 0;
  DenseView table;
};

// Add a host-described form to existing device coefficients. Output is row-major:
// logical index j=b+2^row_bits*i is stored at b*2^(vars-row_bits)+i.
// Sparse duplicate indices are added exactly. The caller completes prior writes
// to output before this call. Calls synchronize their stream before returning.
void add_to(E* device_output, unsigned vars, unsigned row_bits,
            const std::vector<Tensor>& tensors, const std::vector<Entry>& entries,
            const std::vector<EngineTerm>& terms, Timing* timing = nullptr);

// Synchronized zeroing and exact comparison permit reusing the fold buffer for
// hint validation without allocating another full coefficient vector.
void clear(E* device_output, unsigned vars);
bool check_output(const E* device_output, unsigned vars, unsigned row_bits,
                  const EngineTerm& expected, Timing* timing = nullptr);

// Verify an engine-held hint against its complete stated form on the GPU. No
// probabilistic fingerprinting: every coefficient is compared. Scratch is freed
// on return; false means at least one unequal coefficient.
bool check(unsigned vars, const std::vector<Tensor>& tensors,
           const std::vector<Entry>& entries, const std::vector<EngineTerm>& terms,
           const EngineTerm& expected, Timing* timing = nullptr);
}  // namespace pascal_form_device
