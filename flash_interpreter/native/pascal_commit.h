#pragma once
#include <cstddef>
#include <vector>

namespace blk {
struct Code;
struct Table;
struct F;
struct Digest;
struct OracleTreeShape;
struct TreeShape;
}

namespace flash_pascal {
// Host-side views of encoded field rows. Mask rows may have a shorter length.
struct EncodedRows {
  std::size_t rows = 0, n = 0;
  const blk::F *data = nullptr;
};
bool gpu_commitments_enabled();
void encode_rows(const blk::Code &code, const blk::Table &message,
                 const blk::Table &tail, blk::F *output);
void hash_leaves(const blk::OracleTreeShape &shape,
                 const std::vector<EncodedRows> &main,
                 const std::vector<EncodedRows> &mask,
                 const unsigned char *salts, blk::Digest *output);
void build_merkle_level(const blk::TreeShape &shape,
                        const std::vector<blk::Digest> &children,
                        std::vector<blk::Digest> &parents);
void self_test_commitments();
}
