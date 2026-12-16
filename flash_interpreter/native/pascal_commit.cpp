#include "pascal_commit.h"
#include "pascal_encode_device.h"
#include "pascal_merkle_device.h"
#include "phase_timing.h"
#include "code/code.h"
#include "engine/table.h"
#include "tree/opening.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace flash_pascal {
namespace {
using namespace blk;
static_assert(sizeof(F) == sizeof(std::uint64_t) && offsetof(F, v) == 0 && std::is_trivially_copyable_v<F>);
static_assert(sizeof(Digest) == sizeof(pascal_merkle_device::Digest) && std::is_trivially_copyable_v<Digest>);
template<class Timing> void record(const Timing &timing) {
  flash_timing::add(flash_timing::GpuUpload, timing.upload_ms);
  flash_timing::add(flash_timing::GpuKernel, timing.kernel_ms);
  flash_timing::add(flash_timing::GpuDownload, timing.download_ms);
}
pascal_merkle_device::Config config(const Tag &tag) {
  pascal_merkle_device::Config result;
  result.tag_word = tag.word;
  std::copy(std::begin(tag.start.w), std::end(tag.start.w), result.start);
  return result;
}
}

bool gpu_commitments_enabled() {
  static const bool enabled = [] {
    const char *setting = std::getenv("FLASH_PASCAL_CPU_COMMITMENTS");
    return !setting || std::strcmp(setting, "1") != 0;
  }();
  return enabled;
}

void encode_rows(const blk::Code &code, const blk::Table &message,
                 const blk::Table &tail, blk::F *output) {
  using namespace blk;
  if (!code_ok(code) || message.len != code.ell || tail.len != code.r ||
      message.rows != tail.rows || message.deg != tail.deg ||
      (message.deg != 1 && message.deg != E_DEGREE) || !output)
    throw std::runtime_error("invalid Pascal encoding input");
  const auto twiddles = transform_table(code.log_n);
  std::vector<std::uint64_t> coefficients(size_t(1) << code.log_dim(), 0);
  for (size_t row = 0; row < message.rows; ++row) {
    for (unsigned coordinate = 0; coordinate < message.deg; ++coordinate) {
      for (size_t i = 0; i < code.ell; ++i)
        coefficients[code.message_at() + i] = message.a[(row * code.ell + i) * message.deg + coordinate].v;
      for (size_t i = 0; i < code.r; ++i)
        coefficients[code.tail_at() + i] = tail.a[(row * code.r + i) * tail.deg + coordinate].v;
      pascal_encode_device::Timing timing;
      pascal_encode_device::encode(code.log_n, code.log_dim(), coefficients.data(),
          reinterpret_cast<const std::uint64_t *>(twiddles->data()),
          reinterpret_cast<std::uint64_t *>(output + (row * message.deg + coordinate) * code.n()), flash_timing::enabled() ? &timing : nullptr);
      record(timing);
    }
  }
}

void hash_leaves(const blk::OracleTreeShape &shape,
                 const std::vector<EncodedRows> &main,
                 const std::vector<EncodedRows> &mask,
                 const unsigned char *salts, blk::Digest *output) {
  using namespace blk;
  if (!shape.valid() || main.size() != shape.main_symbols.size() ||
      mask.size() != shape.mask_symbols.size() || !salts || !output)
    throw std::runtime_error("invalid Pascal Merkle leaf input");
  std::vector<pascal_merkle_device::RowView> views;
  auto append = [&](const std::vector<EncodedRows> &parts, const std::vector<size_t> &widths, unsigned log_n) {
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto &part = parts[i];
      if (part.rows != widths[i] || (part.rows && (!part.data || part.n != (size_t(1) << log_n))))
        throw std::runtime_error("Pascal Merkle row shape mismatch");
      if (part.rows) views.push_back({reinterpret_cast<const std::uint64_t *>(part.data), part.rows, part.n});
    }
  };
  append(main, shape.main_symbols, shape.log_n);
  append(mask, shape.mask_symbols, shape.log_n_zk);
  const LeafHash hash(shape);
  auto parameters = config(hash.tag);
  parameters.index_base = size_t(1) << shape.log_n;
  parameters.salt_bytes = shape.salt_bytes;
  pascal_merkle_device::Timing timing;
  pascal_merkle_device::hash_leaves(parameters, views.data(), views.size(), salts,
      size_t(1) << shape.log_n, reinterpret_cast<pascal_merkle_device::Digest *>(output), flash_timing::enabled() ? &timing : nullptr);
  record(timing);
}

void build_merkle_level(const blk::TreeShape &shape,
                        const std::vector<blk::Digest> &children,
                        std::vector<blk::Digest> &parents) {
  if (!shape.valid() || children.size() != 2 * parents.size() || parents.empty())
    throw std::runtime_error("invalid Pascal Merkle parent input");
  pascal_merkle_device::Timing timing;
  pascal_merkle_device::hash_parents(config(shape.vertex_tag()),
      reinterpret_cast<const pascal_merkle_device::Digest *>(children.data()), parents.size(),
      reinterpret_cast<pascal_merkle_device::Digest *>(parents.data()), flash_timing::enabled() ? &timing : nullptr);
  record(timing);
}
}
