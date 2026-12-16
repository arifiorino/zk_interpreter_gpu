#pragma once
#include <cstddef>
#include <cstdint>

// This interface deliberately has no vendor includes: CUDA 12.x can compile the
// Pascal kernels, while the ordinary C++ bridge supplies FlashProve's exact tags.
namespace pascal_merkle_device {
struct Digest { std::uint32_t w[8]; };
struct Timing {
  double upload_ms = 0;
  double kernel_ms = 0;
  double download_ms = 0;
};
struct Config {
  std::uint64_t tag_word = 0;
  std::uint32_t start[8] = {}; // BLAKE2b salt (16 bytes), then personalization (16 bytes)
  std::uint64_t index_base = 0; // 2^log_n for leaves; parent hashes always use index zero
  std::uint64_t first_position = 0;
  std::uint32_t salt_bytes = 0; // leaves: 40, 48, 56, or 64
};
struct RowView {
  const std::uint64_t *data = nullptr;
  std::size_t rows = 0;
  std::size_t length = 0; // contiguous row length; positions wrap modulo length
};
// Row views must be ordered exactly as the leaf's symbols: all main rows followed
// by all mask rows. salts/output contain leaf_count entries, starting at
// first_position. Inputs and outputs are host memory. Temporary GPU storage is
// bounded to approximately 96 MiB, independent of the full commitment size.
// Timing, if supplied, is incremented by the CUDA-event durations of every chunk.
// Invalid arguments and CUDA failures throw std::runtime_error.
void hash_leaves(const Config &config, const RowView *views,
                 std::size_t view_count, const std::uint8_t *salts,
                 std::size_t leaf_count, Digest *output, Timing *timing = nullptr);
void hash_parents(const Config &config, const Digest *children,
                  std::size_t parent_count, Digest *output, Timing *timing = nullptr);
} // namespace pascal_merkle_device
