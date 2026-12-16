#pragma once
#include "engine/table.h"
#include "iop/tensor.h"
#include <functional>
#include <memory>
#include <vector>

namespace flash_pascal {
struct FoldInput {
  size_t first_row;
  const blk::Table *message;
  const blk::Table *tail;
};
using TableLookup = std::function<const blk::Table &(blk::TableId)>;
class GpuFolding {
public:
  virtual ~GpuFolding() = default;
  virtual void round(blk::E q[3]) = 0;
  virtual void bind(const blk::E &challenge) = 0;
  virtual void finish(blk::Table &message, blk::Table &tail, blk::Table *coefficients) = 0;
};
bool gpu_folds_enabled();
std::unique_ptr<GpuFolding> prepare_folding(const std::vector<FoldInput> &parts,
    unsigned row_bits, size_t ell, size_t r, const blk::Form &coefficients,
    const TableLookup &table);
void self_test_folding();
}
