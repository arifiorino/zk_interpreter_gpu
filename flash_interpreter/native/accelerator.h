#pragma once

#include <memory>
#include "coins/run_coins.h"
#include "engine/engine.h"
#include "iop/psc.h"

namespace flash_gpu {
void initialize();
void sync();
void check_capacity(unsigned log_n);
std::unique_ptr<blk::Coins> new_coins(const blk::Digest &inputs);
std::unique_ptr<blk::Engine> new_engine();
std::shared_ptr<blk::F> copy_input(const blk::Table &abc);
blk::TableId adopt(blk::Engine &engine, const blk::F *abc, size_t n);
std::unique_ptr<blk::SumcheckProver<blk::E>> inner(
    const blk::F *abc, size_t n, const std::vector<blk::E> &point);
}
