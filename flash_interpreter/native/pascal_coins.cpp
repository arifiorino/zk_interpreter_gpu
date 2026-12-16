#include "pascal_coins.h"
#include "pascal_coins_device.h"
#include "pascal_commit.h"
#include "phase_timing.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace flash_pascal {
namespace {
using namespace blk;
// As in the upstream GPU generator, vary interior check positions with a public
// OS draw. Its failure only makes the check positions fixed; it supplies no
// entropy to the prover's private coins.
u64 sample_turn() {
  static const u64 turn = [] {
    u64 value = 0;
    ssize_t n;
    do n = ::getrandom(&value, sizeof value, 0); while (n < 0 && errno == EINTR);
    return n == ssize_t(sizeof value) ? value : 0;
  }();
  return turn;
}
void check_sample(const CoinKey &key, u32 stream, const u8 *out, size_t at, size_t n) {
  u64 want = coin_word(key, stream, at / 8);
  u8 expected[8];
  for (unsigned j = 0; j < 8; ++j) expected[j] = u8(want >> (8 * j));
  const bool same = std::memcmp(out + at, expected, std::min(size_t(8), n - at)) == 0;
  wipe(&want, sizeof want);
  wipe(expected, sizeof expected);
  if (!same) throw std::runtime_error("Pascal salt generator differs from the CPU reference");
}
}

void PascalCoins::bytes(blk::u8 *out, size_t n) {
  if (n < 64 * 1024) {
    blk::StreamCoins::bytes(out, n);
    return;
  }
  // Exactly one stream per draw, including across GPU chunks. The inherited
  // open() checks thread ownership and records this draw before it is used.
  const auto stream = open(false, n);
  pascal_coins_device::Timing timing;
  try {
    pascal_coins_device::generate_bytes(key().w, stream, 0, n, out,
                                      flash_timing::enabled() ? &timing : nullptr);
    // Verify both ends and varying interior words of every 32 MiB. Proof
    // verification alone cannot detect bad private randomness. Compare with
    // the independent upstream CPU implementation, without printing secrets.
    constexpr size_t chunk = 32 * 1024 * 1024;
    for (size_t offset = 0; offset < n; offset += chunk) {
      const size_t count = std::min(chunk, n - offset);
      const size_t words = (count + 7) / 8;
      check_sample(key(), stream, out, offset, n);
      check_sample(key(), stream, out, offset + 8 * (words - 1), n);
      for (u64 j = 1; j <= 6; ++j) {
        const u64 pick = (sample_turn() + u64(stream) * 0x9e3779b97f4a7c15ull +
                          offset + j * 0xbf58476d1ce4e5b9ull) % words;
        check_sample(key(), stream, out, offset + 8 * pick, n);
      }
    }
  } catch (...) {
    blk::wipe(out, n);
    throw;
  }
  flash_timing::add(flash_timing::GpuUpload, timing.upload_ms);
  flash_timing::add(flash_timing::GpuKernel, timing.kernel_ms);
  flash_timing::add(flash_timing::GpuDownload, timing.download_ms);
}

std::unique_ptr<blk::Coins> new_coins(const blk::Digest &inputs) {
  if (gpu_commitments_enabled()) return blk::run_coins_without_a_seed<PascalCoins>(inputs);
  return blk::run_coins_without_a_seed(inputs);
}

void check_coins_startup() {
  if (!gpu_commitments_enabled()) return;
  // Public test key only: run before obtaining any production seed/key. Host
  // coins_own_test() already checks RFC 8439 and unchanged field rejection.
  blk::CoinKey key;
  for (blk::u32 i = 0; i < 8; ++i) key.w[i] = 0x03020100u + 0x04040404u * i;
  for (const blk::u64 first : {blk::u64(0), blk::u64(29), (blk::u64(1) << 37) - 5}) {
    blk::u8 got[131];
    pascal_coins_device::generate_bytes(key.w, blk::COIN_FIRST_STREAM, first, sizeof got, got);
    for (size_t i = 0; i < sizeof got; ++i) {
      const auto at = first + i;
      const auto expected = blk::u8(blk::coin_word(key, blk::COIN_FIRST_STREAM, at / 8) >> (8 * (at % 8)));
      if (got[i] != expected) throw std::runtime_error("Pascal salt generator startup self-test failed");
    }
  }
}
}
