// CUDA 12.x / Pascal encoding without the main prover's newer CUDA headers.
#pragma once
#include <cstdint>

namespace pascal_encode_device {
struct Timing {
  double upload_ms = 0;
  double kernel_ms = 0;
  double download_ms = 0;
};

// All pointers refer to host memory containing canonical Goldilocks elements.
// coefficients has 2^log_dim words (including zero padding); twiddles has
// 2^log_n words in blk::transform_table order; output has 2^log_n words.
// The transform is identical to blk::Encoder::evaluate. Scratch storage is
// reused per host thread and occupies one codeword plus one twiddle table.
// CUDA errors and invalid dimensions throw std::runtime_error.
void encode(unsigned log_n, unsigned log_dim,
            const std::uint64_t* coefficients,
            const std::uint64_t* twiddles, std::uint64_t* output,
            Timing* timing = nullptr);
}  // namespace pascal_encode_device
