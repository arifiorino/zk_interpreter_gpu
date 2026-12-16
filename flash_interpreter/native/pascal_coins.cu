#include "pascal_coins_device.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace pascal_coins_device {
namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using u8 = std::uint8_t;

// ChaCha20 follows RFC 8439 section 2.3 and blocks/coins/chacha.h. The
// quarter-round ordering originates in D. J. Bernstein's public-domain
// chacha-merged.c (20080118). Only ordinary 32-bit arithmetic is required.
__device__ __forceinline__ void quarter(u32 &a, u32 &b, u32 &c, u32 &d) {
  a += b; d ^= a; d = __funnelshift_l(d, d, 16);
  c += d; b ^= c; b = __funnelshift_l(b, b, 12);
  a += b; d ^= a; d = __funnelshift_l(d, d, 8);
  c += d; b ^= c; b = __funnelshift_l(b, b, 7);
}
#define PASCAL_DOUBLE_ROUND() do { \
  quarter(x0,x4,x8,x12); quarter(x1,x5,x9,x13); \
  quarter(x2,x6,x10,x14); quarter(x3,x7,x11,x15); \
  quarter(x0,x5,x10,x15); quarter(x1,x6,x11,x12); \
  quarter(x2,x7,x8,x13); quarter(x3,x4,x9,x14); \
} while (0)

// One call exposes only the first eight u32 words (four u64 lanes), exactly as
// coin_lane() does. Bytes never use field-element rejection sampling.
__device__ __forceinline__ void chacha_words(u64 out[4], const u32 key[8], u32 stream, u64 call) {
  constexpr u32 c0 = 0x61707865u, c1 = 0x3320646eu;
  constexpr u32 c2 = 0x79622d32u, c3 = 0x6b206574u;
  u32 x0=c0, x1=c1, x2=c2, x3=c3;
  u32 x4=key[0], x5=key[1], x6=key[2], x7=key[3];
  u32 x8=key[4], x9=key[5], x10=key[6], x11=key[7];
  u32 x12=(u32)call, x13=stream, x14=0, x15=(u32)(call >> 32);
  PASCAL_DOUBLE_ROUND(); PASCAL_DOUBLE_ROUND();
  PASCAL_DOUBLE_ROUND(); PASCAL_DOUBLE_ROUND();
  PASCAL_DOUBLE_ROUND(); PASCAL_DOUBLE_ROUND();
  PASCAL_DOUBLE_ROUND(); PASCAL_DOUBLE_ROUND();
  PASCAL_DOUBLE_ROUND(); PASCAL_DOUBLE_ROUND();
  out[0] = u64(u32(x0+c0)) | u64(u32(x1+c1)) << 32;
  out[1] = u64(u32(x2+c2)) | u64(u32(x3+c3)) << 32;
  out[2] = u64(u32(x4+key[0])) | u64(u32(x5+key[1])) << 32;
  out[3] = u64(u32(x6+key[2])) | u64(u32(x7+key[3])) << 32;
}
#undef PASCAL_DOUBLE_ROUND

__global__ void bytes_kernel(const u32 *key, u32 stream, u64 first,
                             std::size_t count, std::size_t calls, u8 *out) {
  const std::size_t thread = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (thread >= calls) return;
  const u64 call = first / 32 + thread;
  u64 words[4];
  chacha_words(words, key, stream, call);
#pragma unroll
  for (int lane=0; lane<4; ++lane) {
    const u64 at = call * 32 + 8 * lane;
    // The common salt path is aligned and writes complete u64 words. An odd
    // starting byte or chunk boundary follows the same byte serialization.
    if (first % 8 == 0 && at >= first && at - first < count && count - (at - first) >= 8)
      reinterpret_cast<u64 *>(out)[(at - first) / 8] = words[lane];
    else {
#pragma unroll
      for (int b=0; b<8; ++b) {
        const u64 index = at + b;
        if (index >= first && index - first < count) out[index - first] = (u8)(words[lane] >> (8*b));
      }
    }
  }
}

void check(cudaError_t error, const char *what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("Pascal coins ") + what + ": " + cudaGetErrorString(error));
}
void require(bool condition, const char *what) {
  if (!condition) throw std::runtime_error(std::string("Pascal coins: ") + what);
}
void wipe_host(void *data, std::size_t bytes) noexcept {
  volatile u8 *at = static_cast<volatile u8 *>(data);
  while (bytes--) *at++ = 0;
}
struct HostKey {
  u32 words[8];
  explicit HostKey(const u32 *from) { std::memcpy(words, from, sizeof words); }
  ~HostKey() { wipe_host(words, sizeof words); }
  HostKey(const HostKey &) = delete;
  HostKey &operator=(const HostKey &) = delete;
};
struct DeviceSecrets {
  u8 *data = nullptr;
  std::size_t bytes;
  explicit DeviceSecrets(std::size_t n) : bytes(n) { check(cudaMalloc((void **)&data, bytes), "allocate private scratch"); }
  // Also attempts a wipe on an error path. If CUDA has lost the device/context,
  // cleanup cannot succeed; the caller still receives the original CUDA error.
  ~DeviceSecrets() {
    if (data) {
      cudaMemset(data, 0, bytes);
      cudaDeviceSynchronize();
      cudaFree(data);
    }
  }
  void clear() {
    check(cudaMemset(data, 0, bytes), "wipe private scratch");
    check(cudaDeviceSynchronize(), "wait for private scratch wipe");
    check(cudaFree(data), "release private scratch");
    data = nullptr;
  }
  DeviceSecrets(const DeviceSecrets &) = delete;
  DeviceSecrets &operator=(const DeviceSecrets &) = delete;
};
struct Events {
  cudaEvent_t event[3] = {};
  Timing *timing;
  explicit Events(Timing *t) : timing(t) {
    if (!timing) return;
    try { for (auto &e : event) check(cudaEventCreate(&e), "create timing event"); }
    catch (...) { for (auto e : event) if (e) cudaEventDestroy(e); throw; }
  }
  ~Events() { for (auto e : event) if (e) cudaEventDestroy(e); }
  void record(int i) { if (timing) check(cudaEventRecord(event[i]), "record timing event"); }
  void elapsed(int begin, int end, double &total) {
    check(cudaEventSynchronize(event[end]), "wait for timing event");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, event[begin], event[end]), "measure timing event");
    total += ms;
  }
};
std::size_t chunk_limit(std::size_t count) {
  std::size_t limit = std::min(count, std::size_t(32) * 1024 * 1024);
  if (const char *setting = std::getenv("PASCAL_COINS_CHUNK_BYTES")) {
    char *end = nullptr;
    errno = 0;
    const auto requested = std::strtoull(setting, &end, 10);
    require(setting[0] >= '0' && setting[0] <= '9' && end && !*end && !errno && requested,
            "PASCAL_COINS_CHUNK_BYTES must be a positive integer");
    if (requested < limit) limit = (std::size_t)requested;
  }
  return limit;
}
} // namespace

void generate_bytes(const std::uint32_t key[8], std::uint32_t stream,
                    std::uint64_t first_byte, std::size_t count,
                    std::uint8_t *output, Timing *timing) {
  if (!count) return;
  require(key && output, "missing context key or byte output");
  require(count - 1 <= std::numeric_limits<u64>::max() - first_byte, "byte range overflows its stream");
  const std::size_t capacity = chunk_limit(count);
  DeviceSecrets scratch(32 + capacity);
  HostKey copy(key);
  Events events(timing);
  events.record(0);
  check(cudaMemcpy(scratch.data, copy.words, sizeof copy.words, cudaMemcpyHostToDevice), "upload context key");
  events.record(1);
  if (timing) events.elapsed(0, 1, timing->upload_ms);
  // No kernel argument contains the key itself: its temporary device allocation
  // and the output allocation are both wiped before the allocation is freed.
  const u32 *device_key = reinterpret_cast<const u32 *>(scratch.data);
  u8 *device_output = scratch.data + 32;
  for (std::size_t offset = 0; offset < count;) {
    const std::size_t chunk = std::min(capacity, count - offset);
    const u64 first = first_byte + offset;
    const std::size_t calls = (first % 32 + chunk + 31) / 32;
    events.record(0);
    bytes_kernel<<<(unsigned)((calls + 127) / 128), 128>>>(device_key, stream, first, chunk, calls, device_output);
    check(cudaGetLastError(), "launch salt expansion");
    events.record(1);
    check(cudaMemcpy(output + offset, device_output, chunk, cudaMemcpyDeviceToHost), "download salt bytes");
    events.record(2);
    if (timing) {
      events.elapsed(0, 1, timing->kernel_ms);
      events.elapsed(1, 2, timing->download_ms);
    }
    offset += chunk;
  }
  scratch.clear();
}
} // namespace pascal_coins_device
