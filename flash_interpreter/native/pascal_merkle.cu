#include "pascal_merkle_device.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace pascal_merkle_device {
namespace {
using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u8 = std::uint8_t;

// The compression and rotations follow blocks/hash/blake2b_f.h and the BLAKE2
// reference implementation (Copyright 2012 Samuel Neves), taken under CC0-1.0.
// Kept independent of vendor headers so CUDA 12.x can target Pascal sm_61.
// __byte_perm and __funnelshift_l are supported by Pascal; no tensor instructions
// or newer warp intrinsics are used here.
template <int N> __device__ __forceinline__ u64 rotate_right(u64 x) {
  const u32 lo = (u32)x, hi = (u32)(x >> 32);
  u32 l, h;
  if (N == 32) l = hi, h = lo;
  else if (N == 24) l = __byte_perm(lo, hi, 0x6543), h = __byte_perm(lo, hi, 0x2107);
  else if (N == 16) l = __byte_perm(lo, hi, 0x5432), h = __byte_perm(lo, hi, 0x1076);
  else l = __funnelshift_l(hi, lo, 1), h = __funnelshift_l(lo, hi, 1);
  return (u64)h << 32 | l;
}
constexpr u64 IV0 = 0x6a09e667f3bcc908ULL, IV1 = 0xbb67ae8584caa73bULL;
constexpr u64 IV2 = 0x3c6ef372fe94f82bULL, IV3 = 0xa54ff53a5f1d36f1ULL;
constexpr u64 IV4 = 0x510e527fade682d1ULL, IV5 = 0x9b05688c2b3e6c1fULL;
constexpr u64 IV6 = 0x1f83d9abfb41bd6bULL, IV7 = 0x5be0cd19137e2179ULL;

#define PASCAL_B2_G(r,i,a,b,c,d) do { \
  a = a + b + m[sigma[r][2*i]]; d = rotate_right<32>(d ^ a); \
  c = c + d; b = rotate_right<24>(b ^ c); \
  a = a + b + m[sigma[r][2*i+1]]; d = rotate_right<16>(d ^ a); \
  c = c + d; b = rotate_right<63>(b ^ c); \
} while (0)
#define PASCAL_B2_ROUND(r) do { \
  PASCAL_B2_G(r,0,v[0],v[4],v[8],v[12]); \
  PASCAL_B2_G(r,1,v[1],v[5],v[9],v[13]); \
  PASCAL_B2_G(r,2,v[2],v[6],v[10],v[14]); \
  PASCAL_B2_G(r,3,v[3],v[7],v[11],v[15]); \
  PASCAL_B2_G(r,4,v[0],v[5],v[10],v[15]); \
  PASCAL_B2_G(r,5,v[1],v[6],v[11],v[12]); \
  PASCAL_B2_G(r,6,v[2],v[7],v[8],v[13]); \
  PASCAL_B2_G(r,7,v[3],v[4],v[9],v[14]); \
} while (0)

__device__ __forceinline__ void compress(u64 h[8], const u64 m[16], u64 bytes, bool last) {
  constexpr u8 sigma[12][16] = {
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
    {11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
    {7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
    {9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
    {2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
    {12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
    {13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
    {6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
    {10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0},
    {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
    {14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3}
  };
  u64 v[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = h[i];
  v[8] = IV0; v[9] = IV1; v[10] = IV2; v[11] = IV3;
  v[12] = IV4 ^ bytes; v[13] = IV5;
  v[14] = IV6 ^ (last ? ~u64(0) : u64(0)); v[15] = IV7;
  PASCAL_B2_ROUND(0); PASCAL_B2_ROUND(1); PASCAL_B2_ROUND(2);
  PASCAL_B2_ROUND(3); PASCAL_B2_ROUND(4); PASCAL_B2_ROUND(5);
  PASCAL_B2_ROUND(6); PASCAL_B2_ROUND(7); PASCAL_B2_ROUND(8);
  PASCAL_B2_ROUND(9); PASCAL_B2_ROUND(10); PASCAL_B2_ROUND(11);
#pragma unroll
  for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}
#undef PASCAL_B2_ROUND
#undef PASCAL_B2_G

__device__ __forceinline__ void begin(u64 h[8], const Config &config) {
  h[0] = IV0 ^ 0x01010020ULL; h[1] = IV1; h[2] = IV2; h[3] = IV3;
  h[4] = IV4 ^ (config.start[0] | (u64)config.start[1] << 32);
  h[5] = IV5 ^ (config.start[2] | (u64)config.start[3] << 32);
  h[6] = IV6 ^ (config.start[4] | (u64)config.start[5] << 32);
  h[7] = IV7 ^ (config.start[6] | (u64)config.start[7] << 32);
}
__device__ __forceinline__ Digest finish(const u64 h[8]) {
  Digest d;
#pragma unroll
  for (int i = 0; i < 4; ++i) d.w[2*i] = (u32)h[i], d.w[2*i+1] = (u32)(h[i] >> 32);
  return d;
}

// Each thread hashes one complete column. The input is row-major, so neighboring
// threads load neighboring symbols at each compression word.
__global__ void leaves_kernel(Config config, const u64 *rows, const u64 *salts,
                              std::size_t count, std::size_t width,
                              u64 salt_word, u64 total_words, Digest *out) {
  const std::size_t x = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= count) return;
  u64 h[8];
  begin(h, config);
  const std::size_t salt_words = config.salt_bytes / 8;
  for (u64 at = 0; at < total_words; at += 16) {
    u64 m[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const u64 word = at + i;
      u64 value = 0;
      if (word == 0) value = config.tag_word;
      else if (word == 1) value = config.index_base + config.first_position + x;
      else if (word < 2 + width) value = rows[(word - 2) * count + x];
      else if (word >= salt_word && word < total_words)
        value = salts[x * salt_words + word - salt_word];
      m[i] = value;
    }
    const bool last = at + 16 >= total_words;
    compress(h, m, (last ? total_words : at + 16) * 8, last);
  }
  out[x] = finish(h);
}

__global__ void parents_kernel(Config config, const Digest *children,
                               std::size_t count, Digest *out) {
  const std::size_t x = (std::size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (x >= count) return;
  u64 h[8], m[16] = {};
  begin(h, config);
  m[0] = config.tag_word;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    m[2+i] = children[2*x].w[2*i] | (u64)children[2*x].w[2*i+1] << 32;
    m[6+i] = children[2*x+1].w[2*i] | (u64)children[2*x+1].w[2*i+1] << 32;
  }
  compress(h, m, 80, true);
  out[x] = finish(h);
}

void check(cudaError_t error, const char *what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("Pascal Merkle ") + what + ": " + cudaGetErrorString(error));
}
void require(bool condition, const char *what) {
  if (!condition) throw std::runtime_error(std::string("Pascal Merkle: ") + what);
}
struct DeviceBuffer {
  unsigned char *data = nullptr;
  explicit DeviceBuffer(std::size_t bytes) { check(cudaMalloc((void **)&data, bytes), "allocate scratch"); }
  ~DeviceBuffer() { if (data) cudaFree(data); }
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
};
struct Events {
  cudaEvent_t event[4] = {};
  Timing *timing;
  explicit Events(Timing *t) : timing(t) {
    if (!timing) return;
    try { for (auto &e : event) check(cudaEventCreate(&e), "create timing event"); }
    catch (...) { for (auto e : event) if (e) cudaEventDestroy(e); throw; }
  }
  ~Events() { for (auto e : event) if (e) cudaEventDestroy(e); }
  void record(int i) { if (timing) check(cudaEventRecord(event[i]), "record timing event"); }
  void add() {
    if (!timing) return;
    check(cudaEventSynchronize(event[3]), "wait for timing event");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, event[0], event[1]), "measure upload"); timing->upload_ms += ms;
    check(cudaEventElapsedTime(&ms, event[1], event[2]), "measure kernel"); timing->kernel_ms += ms;
    check(cudaEventElapsedTime(&ms, event[2], event[3]), "measure download"); timing->download_ms += ms;
  }
};
std::size_t chunk_limit(std::size_t bytes_per_leaf, std::size_t count) {
  constexpr std::size_t budget = 96 * 1024 * 1024;
  std::size_t limit = std::min(count, std::max(std::size_t(1), budget / bytes_per_leaf));
  if (const char *setting = std::getenv("PASCAL_HASH_CHUNK_LEAVES")) {
    char *end = nullptr;
    errno = 0;
    unsigned long long requested = std::strtoull(setting, &end, 10);
    require(setting[0] >= '0' && setting[0] <= '9' && end && !*end && !errno && requested,
            "PASCAL_HASH_CHUNK_LEAVES must be a positive integer");
    if (requested < limit) limit = (std::size_t)requested;
  }
  return limit;
}
} // namespace

void hash_leaves(const Config &config, const RowView *views,
                 std::size_t view_count, const std::uint8_t *salts,
                 std::size_t leaf_count, Digest *output, Timing *timing) {
  if (!leaf_count) return;
  require(views && view_count && salts && output, "missing leaf input or output");
  require(config.salt_bytes >= 40 && config.salt_bytes <= 64 && config.salt_bytes % 8 == 0,
          "leaf salt length must be 40, 48, 56, or 64 bytes");
  constexpr u64 max_index = (u64(1) << 63) - 1;
  require(config.index_base <= max_index && config.first_position <= max_index - config.index_base &&
          leaf_count - 1 <= max_index - config.index_base - config.first_position, "leaf index exceeds format bound");
  std::size_t width = 0;
  for (std::size_t i = 0; i < view_count; ++i) {
    if (!views[i].rows) continue;
    require(views[i].data && views[i].length, "missing encoded row data");
    require(views[i].rows < (std::size_t(1) << 24) &&
            width < (std::size_t(1) << 24) - views[i].rows, "too many leaf symbols");
    require(views[i].length <= std::numeric_limits<std::size_t>::max() / views[i].rows,
            "encoded row size overflows");
    width += views[i].rows;
  }
  require(width && ((config.tag_word >> 32) & 0xffffff) == width &&
          (config.tag_word >> 56) * 8 == config.salt_bytes, "leaf tag does not match rows or salt length");
  const std::size_t bytes_per_leaf = width * 8 + config.salt_bytes + sizeof(Digest);
  const std::size_t capacity = chunk_limit(bytes_per_leaf, leaf_count);
  const std::size_t row_bytes = width * capacity * 8;
  const std::size_t salt_bytes = capacity * config.salt_bytes;
  DeviceBuffer scratch(capacity * bytes_per_leaf);
  u64 *device_rows = reinterpret_cast<u64 *>(scratch.data);
  u64 *device_salts = reinterpret_cast<u64 *>(scratch.data + row_bytes);
  Digest *device_output = reinterpret_cast<Digest *>(scratch.data + row_bytes + salt_bytes);
  std::vector<u64> packed(width * capacity);
  Events events(timing);
  u64 salt_word = 2 + width;
  if ((salt_word % 16) + config.salt_bytes / 8 > 16) salt_word = (salt_word / 16 + 1) * 16;
  const u64 total_words = salt_word + config.salt_bytes / 8;
  for (std::size_t offset = 0; offset < leaf_count; offset += capacity) {
    const std::size_t count = std::min(capacity, leaf_count - offset);
    std::size_t row = 0;
    for (std::size_t i = 0; i < view_count; ++i) {
      const RowView &view = views[i];
      for (std::size_t r = 0; r < view.rows; ++r, ++row) {
        std::size_t copied = 0;
        std::size_t position = (config.first_position + offset) % view.length;
        while (copied < count) {
          const std::size_t take = std::min(count - copied, view.length - position);
          std::memcpy(packed.data() + row * count + copied,
                      view.data + r * view.length + position, take * 8);
          copied += take;
          position = 0;
        }
      }
    }
    events.record(0);
    check(cudaMemcpy(device_rows, packed.data(), width * count * 8, cudaMemcpyHostToDevice), "upload leaf symbols");
    check(cudaMemcpy(device_salts, salts + offset * config.salt_bytes, count * config.salt_bytes,
                     cudaMemcpyHostToDevice), "upload leaf salts");
    events.record(1);
    Config chunk = config;
    chunk.first_position += offset;
    leaves_kernel<<<(unsigned)((count + 127) / 128), 128>>>(chunk, device_rows, device_salts,
                                                          count, width, salt_word, total_words, device_output);
    check(cudaGetLastError(), "launch leaf hashing");
    events.record(2);
    check(cudaMemcpy(output + offset, device_output, count * sizeof(Digest), cudaMemcpyDeviceToHost), "download leaf digests");
    events.record(3);
    events.add();
  }
}

void hash_parents(const Config &config, const Digest *children,
                  std::size_t parent_count, Digest *output, Timing *timing) {
  if (!parent_count) return;
  require(children && output, "missing parent input or output");
  require(parent_count <= std::numeric_limits<std::size_t>::max() / (2 * sizeof(Digest)),
          "parent input size overflows");
  const std::size_t capacity = chunk_limit(3 * sizeof(Digest), parent_count);
  DeviceBuffer scratch(capacity * 3 * sizeof(Digest));
  Digest *device_children = reinterpret_cast<Digest *>(scratch.data);
  Digest *device_output = device_children + 2 * capacity;
  Events events(timing);
  for (std::size_t offset = 0; offset < parent_count; offset += capacity) {
    const std::size_t count = std::min(capacity, parent_count - offset);
    events.record(0);
    check(cudaMemcpy(device_children, children + 2 * offset, count * 2 * sizeof(Digest),
                     cudaMemcpyHostToDevice), "upload child digests");
    events.record(1);
    parents_kernel<<<(unsigned)((count + 127) / 128), 128>>>(config, device_children, count, device_output);
    check(cudaGetLastError(), "launch parent hashing");
    events.record(2);
    check(cudaMemcpy(output + offset, device_output, count * sizeof(Digest), cudaMemcpyDeviceToHost), "download parent digests");
    events.record(3);
    events.add();
  }
}
} // namespace pascal_merkle_device
