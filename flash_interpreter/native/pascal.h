#pragma once
#include <memory>
#include <vector>
#include "engine/table.h"
#include "iop/summand.h"

namespace flash_pascal {
void initialize();
void sync();
void check_capacity(unsigned log_n);
std::unique_ptr<blk::SumcheckProver<blk::E>> inner(
    const blk::Table &witness, const std::vector<blk::E> &point);
}
