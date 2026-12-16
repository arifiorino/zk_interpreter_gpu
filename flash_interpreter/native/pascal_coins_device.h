#pragma once
#include <cstddef>
#include <cstdint>

// CUDA 12.x-compatible raw interface; no FlashProve or CUDA headers are needed
// by callers. The key is the already-derived context key, never an entropy seed.
namespace pascal_coins_device {
struct Timing {
  double upload_ms = 0;
  double kernel_ms = 0;
  double download_ms = 0;
};
// Writes count bytes of the selected existing stream, starting at first_byte,
// byte-for-byte equal to StreamCoins::again(stream, first_byte, ..., count).
// Does not open streams or derive keys. All pointers refer to host memory.
// Zero count is a no-op. Range overflow or CUDA errors throw std::runtime_error.
// Device storage is bounded to 32 MiB plus a 32-byte context key and is wiped
// before freeing. An internal host copy of the context key is also wiped.
// If provided, timing accumulates CUDA-event upload/kernel/download durations.
void generate_bytes(const std::uint32_t key[8], std::uint32_t stream,
                    std::uint64_t first_byte, std::size_t count,
                    std::uint8_t *output, Timing *timing = nullptr);
} // namespace pascal_coins_device
